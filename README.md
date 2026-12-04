# Local ETL & RAG API Pipeline (`local-etl-rag-api`)

An end-to-end Python document ingestion, multimodal ETL, vector indexing, and **FastAPI** retrieval-augmented generation service powered by **Qdrant**, **BGE-M3** embeddings (`BAAI/bge-m3`), **PyMuPDF**, and **Google GenAI**.

## Key Capabilities

- **Multimodal Document ETL (`etl.py`)**: Concurrent extraction of HTML/Markdown and PDF documents (via PyMuPDF) with MD5-based incremental deduplication and vision-model summarization for embedded images.
- **Fact Distillation & Cleaning (`wash_chat_history.py`)**: Cleans noisy chat/export logs into structured Markdown facts prior to embedding.
- **Vector Indexing Pipeline (`build_kb.py`)**: Splits cleaned Markdown documents (`RecursiveCharacterTextSplitter`), computes dense embeddings (`BAAI/bge-m3`), and upserts points into **Qdrant**.
- **Confidence-Gated RAG API (`rag_api.py`)**: FastAPI streaming endpoint combining Qdrant similarity thresholding (`SIM_THRESHOLD`) with self-evaluated LLM confidence routing (`CONF_THRESHOLD`) to escalate uncertain queries from a fast model to a stronger reasoning model.

## Project Structure

```text
├── etl.py                  # Multimodal PDF/HTML/Markdown ETL & MD5 sync tracking
├── wash_chat_history.py    # Log & export cleaning into structured Markdown facts
├── build_kb.py             # Text chunking, BGE-M3 embedding & Qdrant indexing
├── rag_api.py              # FastAPI RAG server with confidence-based model routing
├── list_models.py          # Utility to inspect available GenAI models
├── system_prompt.txt       # Configurable system prompt for grounded answers
└── pyproject.toml          # Project dependencies (Python >= 3.12)
```

## Quick Start

1. Copy `.env.example` to `.env` and fill in your credentials:
   ```bash
   cp .env.example .env
   ```
2. Start Qdrant (e.g., `http://localhost:6333`), install dependencies, and run the pipeline stages:
   ```bash
   python etl.py
   python build_kb.py
   uvicorn rag_api:app --host 0.0.0.0 --port 8000
   ```
