import os
import re
import json
import hashlib
import threading
import concurrent.futures
from pathlib import Path
from typing import Set, Dict, Tuple

import fitz  # 引入 PyMuPDF
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from dotenv import load_dotenv

from google import genai
from google.genai import types

# ==========================================
# 1. 环境与路径配置
# ==========================================
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "data" / "takeout_raw"
OUTPUT_DIR = BASE_DIR / "data" / "kb_raw"
STATE_FILE = BASE_DIR / "data" / "sync_state.json"

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("[错误] 缺失 GEMINI_API_KEY，请检查 .env 文件。")

IMAGE_MODEL_NAME = os.environ.get("IMAGE_MODEL_NAME", "gemini-4-hydrogen")

# ==========================================
# 2. 并发环境与锁初始化
# ==========================================
client = genai.Client(api_key=GOOGLE_API_KEY)

STATE_LOCK = threading.Lock()
PROCESSED_FILES_LOCK = threading.Lock()
# 改名：不再只记录图片，也要记录 PDF，防止后续阶段被重复处理
PROCESSED_FILES: Set[str] = set()

MAX_WORKERS = 15


# ==========================================
# 3. 核心工具函数
# ==========================================
def get_file_md5(file_path: Path) -> str:
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        hasher.update(f.read())
    return hasher.hexdigest()


def load_state() -> Dict[str, str]:
    if STATE_FILE.exists():
        with open(STATE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_state(state: Dict[str, str]):
    with open(STATE_FILE, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name)[:100]


def extract_pdf_local(pdf_path: Path) -> str:
    """本地极速提取 PDF 文本 (0 成本，0 延迟)"""
    text_content = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text_content += page.get_text() + "\n"
        return text_content.strip()
    except Exception as e:
        return f"> [PDF 本地解析失败: {e}]\n"


def call_gemini_vision(mime_type: str, data_bytes: bytes) -> str:
    prompt = """
    提取图片中的核心信息（文本、代码、表格或架构逻辑）。
    如果是架构图，请用结构化的Markdown列表描述。
    仅输出Markdown，禁止包含任何类似“好的”、“这是提取的内容”等废话。
    """
    try:
        response = client.models.generate_content(
            model=IMAGE_MODEL_NAME,
            contents=[types.Part.from_bytes(data=data_bytes, mime_type=mime_type), prompt],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            ),
        )
        return response.text.strip()
    except Exception as e:
        return f"\n>[API Extraction Failed: {e}]\n"


# ==========================================
# 4. 业务处理逻辑 (支持图片和 PDF 双并发)
# ==========================================
def process_html_worker(file: Path, sync_state: Dict[str, str]) -> Tuple[int, int]:
    """处理核心 HTML 对话流，内置图片(调API)和PDF(本地)并发提取"""
    file_key = str(file.relative_to(INPUT_DIR))
    current_md5 = get_file_md5(file)

    if sync_state.get(file_key) == current_md5:
        return 0, 1

    print(f"[-] [线程-{threading.get_native_id()}] 正在处理对话流: {file.name}")
    try:
        with open(file, 'r', encoding='utf-8', errors='ignore') as f:
            soup = BeautifulSoup(f, 'html.parser')

        # 1. 拦截并处理图片 <img> 标签
        image_tasks = []
        for img_tag in soup.find_all('img'):
            src = img_tag.get('src', '')
            if src:
                img_path = file.parent / src
                if img_path.exists():
                    image_tasks.append((img_tag, img_path))

        # 2. 拦截并处理附件 <a> 标签 (指向 PDF 等文件)
        pdf_tasks = []
        for a_tag in soup.find_all('a'):
            href = a_tag.get('href', '')
            if href.lower().endswith('.pdf'):
                pdf_path = file.parent / href
                if pdf_path.exists():
                    pdf_tasks.append((a_tag, pdf_path))

        # --- 图片子并发 (走网络 API) ---
        def fetch_image_for_tag(img_tag, img_path):
            print(f"      -> [API] 并发解析图片: {img_path.name}")
            mime_type = f"image/{img_path.suffix.strip('.').lower()}"
            with open(img_path, 'rb') as img_f:
                extracted_text = call_gemini_vision(mime_type, img_f.read())
            with PROCESSED_FILES_LOCK:
                PROCESSED_FILES.add(str(img_path.resolve()))
            return img_tag, img_path.name, extracted_text

        if image_tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as sub_executor:
                futures = [sub_executor.submit(fetch_image_for_tag, tag, path) for tag, path in image_tasks]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        img_tag, img_name, extracted_text = future.result()
                        new_tag = soup.new_tag("div")
                        new_tag.string = f"\n\n> **[图文附件解析 ({img_name})]**\n{extracted_text}\n\n"
                        img_tag.replace_with(new_tag)
                    except Exception as e:
                        print(f"      [X] 关联图片并发失败: {e}")

        # --- PDF 子并发 (走本地 CPU) ---
        def fetch_pdf_for_tag(a_tag, pdf_path):
            print(f"      -> [Local] 本地极速解析 PDF: {pdf_path.name}")
            extracted_text = extract_pdf_local(pdf_path)
            with PROCESSED_FILES_LOCK:
                PROCESSED_FILES.add(str(pdf_path.resolve()))
            return a_tag, pdf_path.name, extracted_text

        if pdf_tasks:
            # 本地解析吃 CPU，并发数不需要太高
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as cpu_executor:
                futures = [cpu_executor.submit(fetch_pdf_for_tag, tag, path) for tag, path in pdf_tasks]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        a_tag, pdf_name, extracted_text = future.result()
                        new_tag = soup.new_tag("div")
                        new_tag.string = f"\n\n> **[PDF 文档解析 ({pdf_name})]**\n{extracted_text}\n\n"
                        # 将超链接替换为解析出的真实文本
                        a_tag.replace_with(new_tag)
                    except Exception as e:
                        print(f"      [X] 关联 PDF 并发失败: {e}")

        # 3. DOM 树处理完毕，转为 Markdown
        md_content = f"# {file.name}\n\n" + md(str(soup), heading_style="ATX", strip=["script", "style"])

        target_file = OUTPUT_DIR / f"{sanitize_filename(file.name)}.md"
        with open(target_file, 'w', encoding='utf-8') as f_out:
            f_out.write(md_content)

        with STATE_LOCK:
            sync_state[file_key] = current_md5
            save_state(sync_state)

        return 1, 0
    except Exception as e:
        print(f"[X] HTML 文件处理失败 {file.name}: {e}")
        return 0, 0


def process_media_worker(file: Path, sync_state: Dict[str, str]) -> Tuple[int, int]:
    """处理独立媒体文件（图片或 PDF）的兜底工作函数"""
    file_key = str(file.relative_to(INPUT_DIR))
    current_md5 = get_file_md5(file)

    if sync_state.get(file_key) == current_md5:
        return 0, 1

    with PROCESSED_FILES_LOCK:
        if str(file.resolve()) in PROCESSED_FILES:
            return 0, 1

    try:
        suffix = file.suffix.lower()
        if suffix == ".pdf":
            print(f"[+] [线程-{threading.get_native_id()}] 发现新增独立 PDF，执行本地解析: {file.name}")
            content = extract_pdf_local(file)
        else:
            print(f"[+] [线程-{threading.get_native_id()}] 发现新增独立图片，触发 API: {file.name}")
            mime_type = f"image/{suffix.strip('.')}"
            with open(file, 'rb') as img_f:
                content = call_gemini_vision(mime_type, img_f.read())

        target_file = OUTPUT_DIR / f"{sanitize_filename(file.name)}.md"
        with open(target_file, 'w', encoding='utf-8') as f_out:
            f_out.write(f"# {file.name}\n\n{content}")

        with STATE_LOCK:
            sync_state[file_key] = current_md5
            save_state(sync_state)

        return 1, 0
    except Exception as e:
        print(f"[X] 媒体文件处理失败 {file.name}: {e}")
        return 0, 0


# ==========================================
# 5. 主控制器
# ==========================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not INPUT_DIR.exists():
        print(f"[X] 输入目录不存在: {INPUT_DIR}")
        return

    print(f"[*] 开始扫描目录 (启用多模态混合并发): {INPUT_DIR}")

    html_files = []
    media_files = []  # 包含图片和 PDF

    for file in INPUT_DIR.rglob("*"):
        if not file.is_file(): continue
        suffix = file.suffix.lower()
        if suffix == ".html":
            html_files.append(file)
        elif suffix in {".png", ".jpg", ".jpeg", ".webp", ".pdf"}:
            media_files.append(file)

    sync_state = load_state()
    total_success = 0
    total_skipped = 0

    print(f"\n[>>> 阶段 1: 并发处理 {len(html_files)} 个 HTML 对话流 <<<]")
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_html_worker, f, sync_state) for f in html_files]
        for future in concurrent.futures.as_completed(futures):
            succ, skip = future.result()
            total_success += succ
            total_skipped += skip

    print(f"\n[>>> 阶段 2: 并发兜底处理 {len(media_files)} 个独立附件 (图片/PDF) <<<]")
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_media_worker, f, sync_state) for f in media_files]
        for future in concurrent.futures.as_completed(futures):
            succ, skip = future.result()
            total_success += succ
            total_skipped += skip

    print(f"\n[OK] 任务极速完成！本次新增/更新 {total_success} 个文件，跳过已处理文件 {total_skipped} 个。")


if __name__ == '__main__':
    main()


