import os
import time
from pathlib import Path
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
from google.genai import types
from tqdm import tqdm
from dotenv import load_dotenv
import concurrent.futures
load_dotenv()
# ================= 1. 目录与全局配置 =================
BASE_DIR = Path(__file__).resolve().parent
RAW_MD_DIR = BASE_DIR / "data" / "app_html"
CLEAN_MD_DIR = BASE_DIR / "data" / "kb_cleaned"

# 确保输出目录存在
CLEAN_MD_DIR.mkdir(parents=True, exist_ok=True)

FAST_MODEL = os.environ.get("FAST_MODEL")
print(f"[*] 正在初始化原生 Google GenAI Client, 模型: {FAST_MODEL} ...")
genai_client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

# 专门针对聊天记录/APP导出数据的提纯 Prompt
CHAT_WASH_PROMPT = """
你是一个严谨的个人知识库整理专家。以下是一段用户与AI的对话历史或应用导出的记录片段。
请你剔除所有的问候语、闲聊、中间试错的废话、报错代码的无用堆叠以及无意义的语气词。
请将这段记录中【真正有价值的知识点、最终解决问题的方案、核心逻辑或客观事实】提取并总结出来。
如果这段记录全是闲聊或无价值内容，请直接回复 "NO_FACTS"。

记录片段：
-------------------
{text}
-------------------
请直接输出提纯后的客观事实（使用清晰的 Markdown 列表格式）：
"""

def _make_api_call(prompt_text):
    response = genai_client.models.generate_content(
        model=FAST_MODEL,
        contents=prompt_text,
        config=types.GenerateContentConfig(
            temperature=0.1,
            safety_settings=[
                types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold=types.HarmBlockThreshold.BLOCK_NONE),
                types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HARASSMENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
                types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
                types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
            ]
        )
    )
    return response.text.strip()

# ================= 2. 强力请求函数 =================
def call_gemini_for_chat(text: str, max_retries: int = 5) -> str:
    prompt_text = CHAT_WASH_PROMPT.format(text=text)

    for attempt in range(max_retries):
        try:
            # 【核心修改】：使用单线程池限制执行时间，不改动任何 HTTP 底层配置
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_make_api_call, prompt_text)
                # 强制设定 60 秒应用层超时。如果代理假死，60秒后会强行抛出 TimeoutError
                return future.result(timeout=60.0)

        except concurrent.futures.TimeoutError:
            wait_time = (attempt + 1) * 3
            tqdm.write(f"  [!] 线程级别超时(疑似代理假死)... {wait_time}秒后重试")
            time.sleep(wait_time)

        except Exception as e:
            error_msg = (str(e) + str(type(e).__name__)).lower()
            if any(k in error_msg for k in ["429", "quota", "503", "timeout", "ssl", "connection", "proxy"]):
                wait_time = (attempt + 1) * 3
                tqdm.write(f"  [!] 网络拥堵深呼吸... {wait_time}秒后重试 (报错: {type(e).__name__})")
                time.sleep(wait_time)
            else:
                raise e

    raise Exception("超过最大重试次数，放弃当前区块。")


# ================= 3. 单文件处理逻辑 =================
def _process_single_chunk(i: int, chunk: str):
    """
    处理单个区块，返回 (索引, 提纯结果, 错误信息)
    保留索引是为了多线程结束后，能按原顺序重新拼装文本。
    """
    if len(chunk) > 8000:
        return i, None, f"  [-] 警告：第 {i + 1} 块异常超长 ({len(chunk)} 字符)，直接跳过！"

    if len(chunk) < 50:
        return i, None, None

    try:
        cleaned_text = call_gemini_for_chat(chunk)
        if "NO_FACTS" not in cleaned_text and len(cleaned_text) > 10:
            return i, cleaned_text, None
        return i, None, None
    except Exception as chunk_e:
        return i, None, f"  [!!! 错误] 第 {i + 1} 块提纯失败！详情: {chunk_e}"


def process_single_html_md(md_file: Path, text_splitter: RecursiveCharacterTextSplitter):
    clean_file_path = CLEAN_MD_DIR / f"{md_file.stem}_clean.md"

    if clean_file_path.exists():
        return "skipped"

    tqdm.write(f"\n[🔎 正在读取与扒皮] -> {md_file.name}")

    try:
        with open(md_file, "r", encoding="utf-8") as f:
            html_content = f.read()

        if len(html_content.strip()) < 20:
            return "too_short"

        tqdm.write(f"  [*] 开始 BeautifulSoup 解析，原始长度: {len(html_content)} 字符...")
        soup = BeautifulSoup(html_content, "html.parser")
        pure_text = soup.get_text(separator="\n\n", strip=True)
        tqdm.write(f"  [+] 纯文本提取完成！洗掉标签后长度为: {len(pure_text)} 字符")

        if len(pure_text.strip()) < 20:
            return "too_short"

        raw_chunks = text_splitter.split_text(pure_text)
        total_chunks = len(raw_chunks)
        tqdm.write(f"  [+] 文本分块完毕！共拆分为 {total_chunks} 个区块。准备【多线程】并发请求大模型...")

        cleaned_facts_dict = {}  # 用字典暂存结果，Key 为索引 i，保证最后排序不乱

        # =================【核心修改：多线程并发】=================
        # 建议设置为 3 到 5。设为 5 的话，原本 1.5 小时可以缩短到 20 分钟左右。
        CHUNK_WORKERS = 10

        with concurrent.futures.ThreadPoolExecutor(max_workers=CHUNK_WORKERS) as executor:
            # 提交所有任务
            futures = {executor.submit(_process_single_chunk, i, chunk): i for i, chunk in enumerate(raw_chunks)}

            # 使用 as_completed 配合 tqdm 显示实时并发进度
            for future in tqdm(concurrent.futures.as_completed(futures), total=total_chunks,
                               desc=f"并发提纯 ({md_file.stem[:10]}...)", leave=False):
                i, cleaned_text, err_msg = future.result()

                if err_msg:
                    tqdm.write(err_msg)
                if cleaned_text:
                    cleaned_facts_dict[i] = cleaned_text

                # 线程间的轻微休眠，防止瞬间并发把代理打挂
                time.sleep(0.5)
        # =========================================================

        # 如果提取到了有效知识，按原始索引排序拼装
        if cleaned_facts_dict:
            # 按照 key (索引 i) 从小到大排序，确保时间线顺畅
            sorted_facts = [cleaned_facts_dict[k] for k in sorted(cleaned_facts_dict.keys())]

            with open(clean_file_path, "w", encoding="utf-8") as f:
                f.write("\n\n---\n\n".join(sorted_facts))
            tqdm.write(f"  [✓] {md_file.name} 洗练完成并保存！")
            return "success"
        else:
            tqdm.write(f"  [-] {md_file.name} 没有提取到任何有效事实。")
            return "no_facts"

    except Exception as e:
        tqdm.write(f"\n[X] 处理文件失败 {md_file.name}: {e}")
        return "error"


# ================= 4. 批量执行入口 =================
def wash_app_html_documents():
    print(f"\n[>>> 特殊数据清洗 <<<] 开始处理 APP 导出带 HTML 标签的文件...")

    raw_files = list(RAW_MD_DIR.rglob("*.md"))
    if not raw_files:
        print(f"[!] 没找到原始文件，请检查 {RAW_MD_DIR} 目录。")
        return

    # 分割器配置：针对聊天记录优化，保留更大区块以维持上下文
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=400,
        separators=["\n\n\n", "\n\n", "\n", " ", ""]  # 加上空格和空字符防死锁
    )

    stats = {"success": 0, "skipped": 0, "no_facts": 0, "too_short": 0, "error": 0}

    # 单线程稳扎稳打执行，防止超大聊天记录导致代理假死
    for f in tqdm(raw_files, desc="清洗进度"):
        status = process_single_html_md(f, text_splitter)
        stats[status] += 1

    print(f"\n[+] 聊天记录与 APP 数据脱水全部完成！")
    print(
        f"    统计 -> 成功提取: {stats['success']} | 已跳过(断点): {stats['skipped']} | 无有效事实: {stats['no_facts']} | 长度过短: {stats['too_short']} | 报错: {stats['error']}")


if __name__ == "__main__":
    wash_app_html_documents()