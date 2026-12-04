import os
import re
import uuid
import httpx
import base64
import asyncio
import json
from google import genai
from dotenv import load_dotenv
from google.genai import types
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Union, Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
from fastapi.responses import StreamingResponse

load_dotenv()


# ---------------------------------------------------------
# 1. 全局单例与配置
# ---------------------------------------------------------
class Config:
    QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
    COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", "knowledge_base")
    EMBEDDING_MODEL = "BAAI/bge-m3"
    TOKEN_LIMIT = 2048

    IMAGE_MODEL_NAME = os.environ.get("IMAGE_MODEL_NAME", "gemini-4-hydrogen")
    GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

    # [新增] 路由配置
    FAST_MODEL = os.environ.get("FAST_MODEL", "gemini-4-hydrogen")  # 充当先锋与裁判
    PRO_MODEL = os.environ.get("PRO_MODEL", "gemini-4-hydrogen")  # 终极降级模型
    SIM_THRESHOLD = 0.40  # 策略三：Qdrant 向量检索最低置信度阈值
    CONF_THRESHOLD = 70  # 策略一：Flash 自我评估最低置信度阈值

    try:
        with open("system_prompt.txt", "r", encoding="utf-8") as f:
            CUSTOM_PROMPT = f.read().strip()
    except FileNotFoundError:
        CUSTOM_PROMPT = "你是一个资深后端开发专家。请提供客观、去情绪化的技术决策支持。"


class AppState:
    embedder: Optional[SentenceTransformer] = None
    qdrant: Optional[QdrantClient] = None


if not Config.GOOGLE_API_KEY:
    raise ValueError("[错误] 缺失 GEMINI_API_KEY，请检查 .env 文件。")
client = genai.Client(api_key=Config.GOOGLE_API_KEY)

class RAGEvaluationSchema(BaseModel):
    answer: str = Field(description="基于提供的参考资料生成的具体回答。")
    confidence: int = Field(description="0到100的整数。如果资料不足或你不确定，必须给出低于 70 的低分。")



# ---------------------------------------------------------
# 2. 生命周期管理 (Lifespan)
# ---------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时加载模型与 DB 客户端
    print("Loading BGE-M3 model on CPU...")
    AppState.embedder = SentenceTransformer(Config.EMBEDDING_MODEL, device="cpu")

    print("Connecting to Qdrant...")
    AppState.qdrant = QdrantClient(url=Config.QDRANT_URL)

    yield  # 释放控制权给 FastAPI 运行

    # 停止时清理资源
    print("Shutting down resources...")
    AppState.qdrant.close()
    AppState.embedder = None
app = FastAPI(lifespan=lifespan)

# ---------------------------------------------------------
# 3. Pydantic 数据模型 (OpenAI Compatible)
# ---------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]  # 支持纯文本或多模态 List

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    stream: Optional[bool] = False
    max_tokens: Optional[int] = 2048
    temperature: Optional[float] = 0.7


def parse_data_uri(uri: str) -> tuple[Optional[str], Optional[bytes]]:
    """解析 OpenAI 格式的 Base64 Data URI (安全高效版)"""
    # 格式: data:image/jpeg;base64,/9j/4AAQSkZ...
    if not uri.startswith("data:"):
        return None, None

    try:
        # 仅分割两次，避免解析整个 base64 字符串的开销
        header, base64_data = uri.split(",", 1)
        mime_type = header.split(";", 1)[0].replace("data:", "")
        return mime_type, base64.b64decode(base64_data)
    except Exception:
        return None, None


async def async_resolve_multimodal(messages: List[ChatMessage]) -> List[dict]:
    """多模态降维: 解析 Base64，调用 Gemini 提取内容，拦截视频/超大文件"""
    resolved_messages = []

    # 设定软限制：Base64 字符串长度 20,000,000 约等于 15MB 的原始文件
    MAX_BASE64_LENGTH = 20_000_000

    for msg in messages:
        if isinstance(msg.content, str):
            resolved_messages.append({"role": msg.role, "content": msg.content})
            continue

        text_parts = []
        for part in msg.content:
            if part.get("type") == "text":
                text_parts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                img_url_dict = part.get("image_url", {})
                actual_uri = img_url_dict if isinstance(img_url_dict, str) else img_url_dict.get("url", "")

                # 1. 拦截 URL 形式
                if actual_uri.startswith("http"):
                    text_parts.append("[系统拦截: 暂不支持公网 URL 形式的文件，请直接粘贴文件本身]")
                    continue

                # 2. 体积保护拦截
                if len(actual_uri) > MAX_BASE64_LENGTH:
                    text_parts.append("[系统拦截: 上传的文件体积过大(>15MB)，为保障系统稳定性，已拒绝处理]")
                    continue

                # 3. 解析 MIME
                mime_type, data_bytes = parse_data_uri(actual_uri)

                if mime_type and data_bytes:
                    # 4. 视频类型拦截
                    if mime_type.startswith("video/"):
                        text_parts.append("[系统拦截: 当前 API 架构不支持直接解析视频文件，请提取关键帧截图后重新上传]")
                        continue

                    # 正常处理 图片/PDF/Word
                    gemini_text = await asyncio.to_thread(call_gemini_vision, mime_type, data_bytes)

                    file_type = "文档/PDF" if "pdf" in mime_type or "word" in mime_type else "图像"
                    text_parts.append(f"\n[用户上传了{file_type}，视觉模型解析结果如下：\n{gemini_text}\n]\n")
                else:
                    text_parts.append("[无效的文件数据格式]")

        resolved_messages.append({
            "role": msg.role,
            "content": "\n".join(text_parts)
        })
    return resolved_messages


def call_gemini_vision(mime_type: str, data_bytes: bytes) -> str:
    # 判断媒体大类，动态调整提示词重点
    media_category = "文档" if "pdf" in mime_type or "word" in mime_type else "图像"

    prompt = f"""
    请作为专业的数据提取器，解析提供的{media_category}内容。遵循以下绝对规则：
    1. 如果是架构图/流程图：用结构化的 Markdown 列表清晰描述模块关系与数据流向。
    2. 如果是代码/报错截图：精确提取完整的代码片段或 Error Log。
    3. 如果是长文档 (PDF/Word)：提取核心摘要、关键数据指标和重要结论。
    4. 如果是包含表格的内容：还原为 Markdown 表格格式。

    仅输出提取到的纯内容，绝对禁止包含“好的”、“这是为您提取的内容”等任何修辞性废话。
    """
    try:
        response = client.models.generate_content(
            model=Config.IMAGE_MODEL_NAME,
            contents=[types.Part.from_bytes(data=data_bytes, mime_type=mime_type), prompt],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            ),
        )
        return response.text.strip()
    except Exception as e:
        return f"\n>[API Extraction Failed: {e}]\n"

def build_short_term_memory(cleaned_messages: List[dict]) -> List[dict]:
    """短期记忆: 基于字符长度粗略模拟 Token 滑动窗口截断"""
    current_length = 0
    short_term_window = []
    for msg in reversed(cleaned_messages):
        msg_len = len(msg["content"])
        if current_length + msg_len > (Config.TOKEN_LIMIT * 2):
            break
        short_term_window.insert(0, msg)
        current_length += msg_len
    return short_term_window

# ---------------------------------------------------------
# 5. 异步回写任务 (Continuous Learning)
# ---------------------------------------------------------
def upsert_to_qdrant_task(user_query: str, llm_response: str):
    """静默向量化并写入 Qdrant (Background Task)"""
    try:
        # 拼接对话为单个 Chunk
        chunk_text = f"User: {user_query}\nAssistant: {llm_response}"
        vector = AppState.embedder.encode(chunk_text).tolist()

        AppState.qdrant.upsert(
            collection_name=Config.COLLECTION_NAME,
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={"text": chunk_text, "source": "continuous_learning"}
                )
            ]
        )
        print("Successfully upserted memory to Qdrant.")
    except Exception as e:
        print(f"Failed to upsert memory: {e}")

# ---------------------------------------------------------
# 6. 核心接口 (API Endpoint)
# ---------------------------------------------------------
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, background_tasks: BackgroundTasks):
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages cannot be empty")

    resolved_history = await async_resolve_multimodal(req.messages)
    current_query_text = resolved_history[-1]["content"]
    short_term_memory = build_short_term_memory(resolved_history[:-1])

    is_system_call = "give this conversation a name" in current_query_text.lower() or \
                     "name this conversation" in current_query_text.lower()

    rag_context = ""
    is_rag_intercepted = False
    highest_score = 0.0

    if is_system_call:
        print("[System] 拦截到 Chatbox 自动生成标题请求，跳过 RAG 与记忆落库。")
    else:
        # 2. 正常长期记忆检索 (RAG Retrieval)
        query_vector = await asyncio.to_thread(AppState.embedder.encode, current_query_text)
        response_qdrant = await asyncio.to_thread(
            AppState.qdrant.query_points,
            collection_name=Config.COLLECTION_NAME,
            query=query_vector.tolist(),
            limit=50,
            score_threshold=0.35
        )

        if response_qdrant.points:
            highest_score = response_qdrant.points[0].score
        else:
            highest_score = 0.0

        print(f"\n================[RAG 召回结果] ================")
        print(f"Top-1 Score: {highest_score:.4f} (Global Block Threshold: {Config.SIM_THRESHOLD})")

        if highest_score < Config.SIM_THRESHOLD:
            print("[Intercept] 触发策略三：最高相似度低于拦截阈值，阻断大模型 API 调用。")
            is_rag_intercepted = True
        else:
            retrieved_texts = []
            for hit in response_qdrant.points:
                payload = hit.payload or {}
                text = payload.get("text") or payload.get("content") or payload.get("page_content") or ""
                if text: retrieved_texts.append(text)
            rag_context = "\n\n---\n\n".join(retrieved_texts)
            print(f"召回 Chunk 数量: {len(retrieved_texts)}")
        print(f"================================================\n")

    # ================= [修改: Prompt 分层约束与仲裁规则] =================

    # 1. 专门给 Flash 裁判的指令：严苛、识别冲突、打分
    flash_system_instruction = f"""{Config.CUSTOM_PROMPT}
                                =========================================[RAG 检索到的背景知识 (Context)]
                                {rag_context}
                                =========================================
                                [约束与仲裁规则]:
                                1. 请严格基于上述 Context 回答用户问题。
                                2. 【去重与合并】：如果 Context 中有多条重复的信息，请提取合并，不要啰嗦。
                                3. 【冲突判定】(核心)：如果 Context 中存在相互矛盾的说法（例如方案 A 与方案 B 冲突，或者时间线对不上），并且你无法凭借常识判断哪个是唯一正确的，**请务必在 confidence 参数中给出低于 {Config.CONF_THRESHOLD} 的分数**。
                                4. 如果 Context 完全无关，也请给极低的 confidence。
                                """

    # 2. 专门给 Pro 先锋的指令：深度推理、解释冲突、还原真相
    pro_system_instruction = f"""{Config.CUSTOM_PROMPT}
                            =========================================
                            [RAG 检索到的背景知识 (Context)]
                            {rag_context}
                            =========================================
                            [深度推理与冲突消解指令]:
                            你是一个高级技术架构师。当前知识库中召回的背景知识可能存在信息量庞大、不同时期演进的版本冲突、或细节上的矛盾。
                            请你：
                            1. 仔细对比 Context 中的信息差异。
                            2. 如果存在矛盾说法，不要随意屏蔽其中一个，而是要向用户指出“知识库中存在不同维度的说法”，并客观列出差异（如有可能，推断其演进逻辑或适用场景）。
                            3. 综合所有有效碎片，提供一个全面、专业、具有洞察力的最终回答。
                            """
    # =================================================================

    final_messages = short_term_memory + [resolved_history[-1]]
    gemini_contents = []
    for msg in final_messages:
        role_map = "user" if msg["role"] in ["user", "system"] else "model"
        gemini_contents.append(types.Content(role=role_map, parts=[types.Part.from_text(text=msg["content"])]))

    llm_text = ""
    used_model = "system-intercept"

    if is_system_call:
        used_model = Config.FAST_MODEL
        gemini_response = await asyncio.to_thread(
            client.models.generate_content,
            model=used_model,
            contents=gemini_contents,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            ),
        )
        llm_text = gemini_response.text

    elif is_rag_intercepted:
        llm_text = f"> [系统拦截] 抱歉，在本地知识库中未找到与您问题相关的内容（最高相关度 {highest_score:.2f} < 阈值 {Config.SIM_THRESHOLD}）。已为您拦截 API 请求以节约成本。"

    else:
        # 场景 C：策略一 -> Flash 先试探
        print(f"[Router] 启动策略一：分配任务给 {Config.FAST_MODEL}...")
        used_model = Config.FAST_MODEL
        flash_config = types.GenerateContentConfig(
            system_instruction=flash_system_instruction,  # 使用 Flash 专属 Prompt
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=RAGEvaluationSchema,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )

        try:
            flash_response = await asyncio.to_thread(
                client.models.generate_content,
                model=used_model,
                contents=gemini_contents,
                config=flash_config
            )

            flash_data = json.loads(flash_response.text)
            answer = flash_data.get("answer", "")
            confidence = flash_data.get("confidence", 0)
            print(f"[Router] Flash 判定完毕 | Confidence: {confidence}/100")

            if confidence >= Config.CONF_THRESHOLD:
                print(f"[Router] 置信度达标 (>= {Config.CONF_THRESHOLD})，采纳 Flash 答案。")
                llm_text = answer
            else:
                # 方案 C-2: 降级回退给 Pro 模型
                print(
                    f"[Router] 判定为冲突或高复杂度 (Confidence < {Config.CONF_THRESHOLD})，触发 Fallback 路由给 {Config.PRO_MODEL}...")
                used_model = Config.PRO_MODEL
                pro_config = types.GenerateContentConfig(
                    system_instruction=pro_system_instruction,  # 使用 Pro 专属冲突消解 Prompt
                    temperature=req.temperature,
                    max_output_tokens=req.max_tokens,
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH),
                )
                pro_response = await asyncio.to_thread(
                    client.models.generate_content,
                    model=used_model,
                    contents=gemini_contents,
                    config=pro_config
                )

                # 用户体验优化：在开头明确告知触发了深度冲突分析
                fallback_notice = f"> 💡 **[深度检索模式]**：监测到知识库中包含多维度或存在冲突的资料（Flash Confidence: {confidence}%）。当前由 Pro 模型为您进行深度整合分析...\n\n"
                llm_text = fallback_notice + pro_response.text

        except Exception as e:
            llm_text = f"[服务器内部调用模型失败或 JSON 解析失败: {str(e)}]"

    # =======================================================

    # if not is_system_call and not is_rag_intercepted:
    #     background_tasks.add_task(upsert_to_qdrant_task, current_query_text, llm_text)

    # 7. 流式响应包装 (强制无视前端 req.model，将实际处理的 used_model 塞回给前端)
    if req.stream:
        async def generate_stream():
            chunk = {"id": f"chatcmpl-{uuid.uuid4()}", "object": "chat.completion.chunk", "model": used_model,
                     "choices": [{"index": 0, "delta": {"content": llm_text}, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            end_chunk = {"id": f"chatcmpl-{uuid.uuid4()}", "object": "chat.completion.chunk", "model": used_model,
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(end_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate_stream(), media_type="text/event-stream")
    else:
        return {"id": f"chatcmpl-{uuid.uuid4()}", "object": "chat.completion", "model": used_model, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": llm_text}, "finish_reason": "stop"}]}

