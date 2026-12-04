import os
import time
import hashlib
import concurrent.futures
from pathlib import Path
from typing import List
from tqdm import tqdm
from dotenv import load_dotenv
import uuid
# 原生 Google GenAI SDK (解决模型名称与安全限制报错)
from google import genai
from google.genai import types

# Langchain 组件 (保留其强大的文本切分与向量入库能力)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate

# Qdrant 组件
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

# ==========================================
# 1. 路径与核心配置
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
RAW_MD_DIR = BASE_DIR / "data" / "kb_raw"
CLEAN_MD_DIR = BASE_DIR / "data" / "kb_cleaned"

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", "knowledge_base")
EMBEDDING_MODEL = "BAAI/bge-m3"

# 确保输出目录存在
CLEAN_MD_DIR.mkdir(parents=True, exist_ok=True)

# 模型与并发配置
FAST_MODEL = os.environ.get("FAST_MODEL", "gemini-4-hydrogen")

# 【核心参数】多线程并发数。建议 10~20，视你的 API 账号限流情况而定
MAX_WORKERS = 1

print(f"[*] 正在初始化原生 Google GenAI Client, 模型: {FAST_MODEL} ...")
genai_client = genai.Client(
    api_key=os.environ.get("GOOGLE_API_KEY")
)
WASH_PROMPT = PromptTemplate.from_template("""
你是一个严谨的知识库数据清洗专家。请从以下文本中提取出所有客观、有价值的关键事实信息。

【处理原则】：
1. 绝对剔除：日常寒暄、系统提示音、时间戳。
2. 绝对剔除：CSS样式表(如color, background)、HTML标签。
3. 重点提取：如果遇到 Markdown 表格（包含 | 分隔符）或技术大纲，请将表格中的“技术分类”及其对应的“核心知识点”完整提取出来。
4. 输出格式：直接使用 Markdown 的无序列表（- ）输出。

5. 无效数据处理：如果原文本全是废话或没有客观事实，请只输出："NO_FACTS"。

【原文本】：
{text}
""")


# ==========================================
# 2. 第一阶段：大模型数据脱水清洗 (多线程版)
# ==========================================
def call_gemini(text: str, max_retries: int = 5) -> str:
    """全面拦截网络抖动、代理断开与限流的强力请求方法"""
    prompt_text = WASH_PROMPT.format(text=text)

    for attempt in range(max_retries):
        try:
            response = genai_client.models.generate_content(
                model=FAST_MODEL,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
                    safety_settings=[
                        types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                                            threshold=types.HarmBlockThreshold.BLOCK_NONE),
                        types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                                            threshold=types.HarmBlockThreshold.BLOCK_NONE),
                        types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                                            threshold=types.HarmBlockThreshold.BLOCK_NONE),
                        types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                                            threshold=types.HarmBlockThreshold.BLOCK_NONE),
                    ]
                )
            )
            return response.text.strip()

        except Exception as e:
            error_msg = (str(e) + str(type(e).__name__)).lower()
            # 【核心修复】：把 timeout, ssl, proxy, connection 全部纳入退避重试的保护伞
            if any(k in error_msg for k in["429", "quota", "503", "timeout", "ssl", "connection", "proxy"]):
                wait_time = (attempt + 1) * 3  # 等待 3秒, 6秒, 9秒...
                tqdm.write(
                    f"[!] 代理或网络拥堵 ({type(e).__name__})，程序正在深呼吸... {wait_time}秒后重试 (剩余: {max_retries - attempt - 1})")
                time.sleep(wait_time)
            else:
                # 只有真正无药可救的报错（如模型不存在、API Key 错误）才抛出
                raise e

    raise Exception("超过最大重试次数，代理可能彻底掉线，放弃当前区块。")


def process_single_file(md_file: Path, pre_splitter: RecursiveCharacterTextSplitter):
    clean_file_path = CLEAN_MD_DIR / f"{md_file.stem}_clean.md"

    if clean_file_path.exists():
        return "skipped"
    tqdm.write(f"\n[🔎 正在处理] -> {md_file.name}")
    try:
        with open(md_file, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if len(content) < 20:
            return "too_short"

        raw_chunks = pre_splitter.split_text(content)
        cleaned_facts = []

        for i, chunk_text in enumerate(raw_chunks):
            try:
                if len(chunk_text) > 8000:
                    print(f"\n[-] 警告：第 {i + 1} 块异常超长 ({len(chunk_text)}字符)，通常为 Base64 或乱码，直接跳过！")
                    continue
                cleaned_text = call_gemini(chunk_text)
                if "NO_FACTS" not in cleaned_text and len(cleaned_text) > 10:
                    cleaned_facts.append(cleaned_text)

                # 【核心修复2】：每个区块清洗成功后，强制休眠 1 秒！
                # 防止超大文件（如你的活动记录）在单个线程里疯狂打满代理的并发池
                time.sleep(1)

            except Exception as chunk_e:
                tqdm.write(f"\n[!!! 错误] 文件 {md_file.name} 第 {i + 1} 块提纯失败！详情: {chunk_e}")

        if cleaned_facts:
            with open(clean_file_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(cleaned_facts))
            return "success"
        else:
            return "no_facts"

    except Exception as e:
        tqdm.write(f"\n[X] 处理文件失败 {md_file.name}: {e}")
        return "error"


def wash_documents():
    print(f"\n[>>> 阶段一 <<<] 开始使用多线程极速脱水清洗 (并发数: {MAX_WORKERS})...")

    raw_files = list(RAW_MD_DIR.rglob("*.md"))
    if not raw_files:
        print("[!] 没找到原始 MD 文件，跳过清洗阶段。")
        return

    pre_splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
        # 加上 " " 和 ""，允许在没有换行符的极端情况下强行切断！
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""]
    )

    stats = {"success": 0, "skipped": 0, "no_facts": 0, "too_short": 0, "error": 0}

    # 多线程并发执行
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_file = {executor.submit(process_single_file, f, pre_splitter): f for f in raw_files}

        for future in tqdm(concurrent.futures.as_completed(future_to_file), total=len(raw_files), desc="清洗进度"):
            status = future.result()
            stats[status] += 1

    print(f"\n[+] 阶段一：数据清洗全部完成！")
    print(
        f"    统计 -> 成功提取: {stats['success']} | 已跳过(缓存): {stats['skipped']} | 无有效事实: {stats['no_facts']} | 报错: {stats['error']}")


# ==========================================
# 3. 第二阶段：切分与 MD5 精确去重 (防冗余)
# ==========================================
def load_clean_and_split() -> List[Document]:
    print(f"\n[>>> 阶段二 <<<] 加载纯净数据进行向量化切分与唯一 UUID 绑定...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=0, # 【核心修改1】提纯后的知识库必须设为 0，否则重叠部分的字符扰动会导致 MD5 失效！
        separators=["\n\n", "\n", "。", "！", "？"]
    )

    final_chunks: List[Document] = []
    seen_hashes = set()
    duplicates_count = 0

    clean_files = list(CLEAN_MD_DIR.rglob("*.md"))

    for md_file in clean_files:
        try:
            with open(md_file, "r", encoding="utf-8") as f:
                content = f.read()
            doc = Document(page_content=content, metadata={"source": md_file.name})
            sub_chunks = text_splitter.split_documents([doc])

            for chunk in sub_chunks:
                text_content = chunk.page_content.strip()
                if not text_content:
                    continue

                # 计算 MD5 并转换为标准的 UUID (Qdrant Point ID 仅接受 UUID 或纯数字)
                md5_hash = hashlib.md5(text_content.encode('utf-8')).hexdigest()
                chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, md5_hash))

                if chunk_uuid not in seen_hashes:
                    seen_hashes.add(chunk_uuid)
                    # 【核心修改2】将生成的 UUID 注入 metadata，供后续入库使用
                    chunk.metadata["_id"] = chunk_uuid
                    final_chunks.append(chunk)
                else:
                    duplicates_count += 1

        except Exception as e:
            print(f"[X] 切分失败 {md_file.name}: {e}")

    print(f"[+] 纯净文档切分完成。")
    print(f"    -> 成功拦截并剔除字面重复区块: {duplicates_count} 个")
    print(f"    -> 最终保留有效 Chunk: {len(final_chunks)} 个")
    return final_chunks


# ==========================================
# 4. 第三阶段：核弹级重建与入库
# ==========================================
def ingest_to_qdrant(chunks: List[Document]):
    print(f"\n[>>> 阶段三 <<<] 初始化 BGE-M3 并增量写入 Qdrant (Upsert)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    client = QdrantClient(url=QDRANT_URL)

    # 【核心修改3】移除核弹重建逻辑 (delete_collection)。仅在库不存在时创建。
    if not client.collection_exists(COLLECTION_NAME):
        print(f"[*] 集合 {COLLECTION_NAME} 不存在，正在创建...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )

    # 实例化连接，不要用 from_documents，因为那会跳过外部注入的 ID
    qdrant_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    batch_size = 500
    total_chunks = len(chunks)
    print(f"[*] 开始计算向量并执行 Upsert (共 {total_chunks} 块，每批 {batch_size} 块)...")

    for i in tqdm(range(0, total_chunks, batch_size), desc="入库进度"):
        batch_chunks = chunks[i: i + batch_size]
        # 提取我们在阶段二生成的 UUID 列表
        batch_ids = [chunk.metadata["_id"] for chunk in batch_chunks]

        try:
            # 【核心修改4】显式传入 ids。Qdrant 底层识别到相同 ID 时，将执行静默更新(无则插入，有则覆盖)，彻底避免冗余向量堆积。
            qdrant_store.add_documents(
                documents=batch_chunks,
                ids=batch_ids
            )
        except Exception as e:
            print(f"\n[X] 批次 {i} 写入失败: {e}")

    print("\n[OK] 🎉 增量入库完毕。任何重复清洗的数据已被安全去重覆盖。")


if __name__ == "__main__":
    # 1. 多线程大模型洗库脱水
    wash_documents()

    # 2. 读取纯净数据、切分、MD5去重
    chunks = load_clean_and_split()

    # 3. 覆盖写入 Qdrant
    if chunks:
        ingest_to_qdrant(chunks)
    else:
        print("[!] 没有产生任何有效的 Chunk，入库终止。")