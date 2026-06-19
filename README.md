# Pakistan Constitution RAG 🏛

> **Retrieval-Augmented Generation system for the Constitution of Pakistan.**
> Ask legal questions and receive grounded, article-cited answers.

[![Python](https://img.shields.io/badge/Python-3.11+-3776ab?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-ff6b6b)](https://trychroma.com)
[![OpenRouter](https://img.shields.io/badge/LLM-OpenRouter-6366f1)](https://openrouter.ai)

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  Web Frontend                    │
│  Question Box · Answer Panel · Article Cards     │
│  Score Bars · Diagnostics · Dark Mode            │
└──────────────────────┬──────────────────────────┘
                       │ HTTP (JSON)
┌──────────────────────▼──────────────────────────┐
│              FastAPI Backend  (app/)             │
│                                                  │
│  POST /ask      → Hybrid Retrieve + LLM Answer  │
│  POST /retrieve → Retrieval Only (no LLM)       │
│  GET  /health   → System status                 │
│  GET  /stats    → Collection statistics         │
└─────┬───────────────────────┬───────────────────┘
      │                       │
┌─────▼────────┐   ┌──────────▼──────────────────┐
│  ChromaDB    │   │  OpenRouter LLM              │
│  (local)     │   │  (mistral / gemma / claude)  │
└─────┬────────┘   └─────────────────────────────┘
      │
┌─────▼─────────────────────────────────────────┐
│           Retrieval Pipeline                   │
│                                               │
│  Semantic Search  60% weight                  │
│  Keyword Overlap  25% weight                  │
│  Article Boost    15% weight                  │
└───────────────────────────────────────────────┘
```

## Project Structure

```
Pakistan-constitution-rag/
├── app/                          # FastAPI backend package
│   ├── main.py                   # Routes, CORS, static file mount
│   ├── config.py                 # All constants & env loading
│   ├── models.py                 # Pydantic request/response models
│   ├── document_loader.py        # PDF / DOCX / TXT loading
│   ├── document_converter.py     # DOCX → PDF conversion
│   ├── chunker.py                # Structure-aware + semantic chunking
│   ├── embeddings.py             # SentenceTransformer singleton
│   ├── vector_store.py           # ChromaDB build / query
│   ├── retriever.py              # Hybrid retrieval + reranking
│   ├── answer_generator.py       # LLM synthesis + context packing
│   └── logger.py                 # JSONL run logging
│
├── scripts/                      # One-time data pipeline
│   ├── check_environment.py      # Step 1 — verify API keys
│   ├── extract_pdf.py            # Step 2 — extract PDF pages
│   ├── chunk_document.py         # Step 3 — semantic chunking
│   ├── build_vectorstore.py      # Step 4 — build ChromaDB
│   └── inspect_vectorstore.py    # Step 5 — interactive CLI tester
│
├── frontend/                     # Static web application
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── data/
│   └── constitution.pdf          # Source document
│
├── output/                       # Generated JSON (gitignored)
├── chroma_db/                    # Vector store (gitignored)
├── logs/                         # Run logs (gitignored)
│
├── .env.example                  # Environment template
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Hassan0-51/Pakistan-constitution-rag.git
cd Pakistan-constitution-rag

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
# Edit .env and add your API keys
```

Required keys in `.env`:

```env
GEMINI_API_KEY=your_gemini_key
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=meta-llama/llama-3-8b-instruct
```

Get a free OpenRouter key at [openrouter.ai](https://openrouter.ai/keys).

### 3. Run the Pipeline (One-Time Setup)

```bash
# Step 1: Verify environment
python -m scripts.check_environment

# Step 2: Extract PDF text
python -m scripts.extract_pdf

# Step 3: Create semantic chunks
python -m scripts.chunk_document

# Step 4: Build vector store
python -m scripts.build_vectorstore
```

> Do not commit your real `.env` file. Keep secrets local and use `.env.example` as the template.

### 4. Start the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Open the Web UI

Navigate to **http://localhost:8000** — the frontend loads automatically.

Interactive API docs: **http://localhost:8000/docs**

---

## API Reference

### `GET /health`
Returns system status and model info.

```json
{
  "status": "ready",
  "documents": 847,
  "embedding_model": "all-MiniLM-L6-v2",
  "llm_model": "mistralai/mistral-7b-instruct",
  "version": "1.0.0"
}
```

### `POST /retrieve`
Retrieval-only — no LLM call. Returns scored chunks.

```json
{
  "question": "fundamental rights of citizens",
  "top_k": 5
}
```

### `POST /ask`
Full RAG: retrieval + LLM answer synthesis.

```json
{
  "question": "What does Article 25 say about equality?",
  "top_k": 8,
  "return_context": false
}
```

---

## CLI Tools

### Test Retrieval Interactively

```bash
python -m scripts.inspect_vectorstore --top-k 5
```

---

## Docker Deployment

```bash
# Build the image (after running the pipeline to produce chroma_db/)
docker build -t pakistan-constitution-rag .

# Run with environment variables
docker run -p 8000:8000 \
  -e OPENROUTER_API_KEY=your_key \
  -e OPENROUTER_MODEL=mistralai/mistral-7b-instruct \
  pakistan-constitution-rag
```

Or with Docker Compose:

```bash
docker-compose up --build
```

---

## Cloud Deployment (Render / Railway)

1. **Run the pipeline locally** to build `chroma_db/`
2. **Commit `chroma_db/`** (remove from `.gitignore` temporarily, or upload separately)
3. **Set environment variables** in the cloud dashboard
4. **Start command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

---

## Retrieval Algorithm

The hybrid retriever combines three signals:

| Signal | Weight (broad) | Weight (filtered) |
|---|---|---|
| Semantic vector similarity | 60% | 55% |
| Keyword token overlap | 25% | 25% |
| Exact article number boost | 15% | 20% |

**Article boost**: If the query mentions "Article 25", chunks from Article 25 receive a `+1.0` boost, making exact-article lookups highly precise.

---

## License

MIT License. See [LICENSE](LICENSE).

---

*Built with FastAPI · ChromaDB · SentenceTransformers · OpenRouter · Python 3.11*
