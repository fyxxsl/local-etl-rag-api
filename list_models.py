import os
import sys
from collections import defaultdict
from google import genai
from google.genai.types import Model
from dotenv import load_dotenv

# 确保在 Windows 控制台环境下正常输出 UTF-8 字符
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ==========================================
# 1. 环境与客户端初始化
# ==========================================
load_dotenv()
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
genai_client = genai.Client(api_key=GOOGLE_API_KEY)

print("=" * 100)
print(f"{'Gemini 全量可用模型列表 (按功能分类)':^90}")
print("=" * 100)

# ==========================================
# 2. 遍历模型并按主要动作进行功能分类
# ==========================================
categorized = defaultdict(list)

for m in genai_client.models.list():
    m: Model = m
    actions = m.supported_actions or []
    
    if 'bidiGenerateContent' in actions:
        cat = "实时双向流 / Live 语音与翻译 (bidiGenerateContent)"
    elif 'embedContent' in actions or 'asyncBatchEmbedContent' in actions:
        cat = "向量嵌入模型 / Embedding (embedContent)"
    elif 'predictLongRunning' in actions:
        cat = "视频生成模型 / Video Generation (predictLongRunning)"
    elif 'generateAnswer' in actions:
        cat = "专属问答模型 (generateAnswer)"
    elif 'generateContent' in actions:
        cat = "常规文本与多模态生成 (generateContent)"
    else:
        cat = "其他功能模型"
        
    categorized[cat].append((m.name, m.display_name, actions))

# ==========================================
# 3. 结构化打印分类输出
# ==========================================
for cat_name, models in categorized.items():
    print(f"\n【{cat_name}】 (共 {len(models)} 个)")
    print("-" * 100)
    for model_id, display_name, actions in models:
        actions_str = ", ".join(actions)
        print(f"  • {model_id:<46} | 名称: {display_name:<30} | 动作: [{actions_str}]")

print("\n" + "=" * 100)