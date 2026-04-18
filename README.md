# 🤖 RAG Chatbot — Enterprise Knowledge Assistant

> Production-ready **Retrieval-Augmented Generation (RAG)** chatbot built with **FastAPI**, **LangChain**, **FAISS**, and a sleek dark-mode frontend.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)
![LangChain](https://img.shields.io/badge/LangChain-0.2-orange)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)

---

## ✨ Features

| Feature | Details |
|---|---|
| 📄 Document ingestion | PDF, TXT, Markdown |
| 🔍 Semantic search | FAISS vector DB with MMR re-ranking |
| 🧠 LLM generation | OpenAI GPT-4o-mini or HuggingFace Mistral |
| ⚡ Streaming responses | Server-Sent Events (SSE) |
| 💬 Chat memory | Per-session ConversationBufferWindowMemory |
| 📊 Evaluation metrics | Retrieval score, latency, keyword coverage |
| 🐳 Docker ready | Multi-stage build + docker-compose |
| 🌐 Frontend | Dark glassmorphism UI with drag-drop upload |
| 🔒 No hallucination | Answers grounded exclusively in uploaded docs |

---

## 🏗️ Architecture

```
Rag-chatbot/
├── src/
│   ├── ingestion.py    → PDF/TXT loading, chunking, embedding, FAISS persistence
│   ├── retrieval.py    → Semantic search, MMR re-ranking, context formatting
│   ├── llm.py          → LLM orchestration, memory, streaming, scoring
│   └── api.py          → FastAPI application (all endpoints)
├── frontend/
│   ├── index.html      → RAG chatbot UI
│   ├── style.css       → Dark glassmorphism design
│   └── app.js          → SSE streaming, drag-drop upload, metrics
├── tests/
│   ├── test_api.py     → API integration tests
│   └── test_ingestion.py → Ingestion & retrieval unit tests
├── Dockerfile          → Multi-stage production Docker image
├── docker-compose.yml  → API + Nginx stack
├── nginx.conf          → Reverse proxy + SSE support
├── requirements.txt    → Pinned dependencies
└── .env.example        → All configuration variables
```

### Request Flow

```
User Query
    │
    ▼
FastAPI /query
    │
    ├─► Retrieval (FAISS semantic search, MMR re-ranking)
    │       └─► Top-K chunks + similarity scores
    │
    ├─► Context formatting (source-annotated text)
    │
    ├─► LangChain LLM (GPT-4o-mini / Mistral)
    │       ├─► System prompt (grounding rules)
    │       ├─► Chat history (session memory)
    │       └─► Streaming tokens (SSE)
    │
    └─► Response + Retrieval Metrics + Latency
```

---

## 🚀 Quick Start

### 1. Clone & set up environment

```bash
git clone <your-repo>
cd Rag-chatbot

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Unix/macOS)
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** First run will download the `sentence-transformers/all-MiniLM-L6-v2` model (~90 MB).

### 3. Configure environment

```bash
# Copy template
copy .env.example .env      # Windows
cp .env.example .env        # Unix

# Edit .env and set your API key:
# OPENAI_API_KEY=sk-...
```

### 4. Run the API

```bash
# From project root
cd src
uvicorn api:app --reload --host 0.0.0.0 --port 8000

# Or directly:
python src/api.py
```

### 5. Open the frontend

Simply open `frontend/index.html` in your browser, or serve it:

```bash
# Python built-in server
python -m http.server 3000 --directory frontend
```

Then visit: `http://localhost:3000`

---

## 🐳 Docker Deployment

### Build and run

```bash
# Copy and fill your env
cp .env.example .env

# Start everything
docker compose up --build -d

# View logs
docker compose logs -f api
```

- **API**: `http://localhost:8000`
- **Frontend**: `http://localhost:80`
- **API Docs**: `http://localhost:8000/docs`

### Stop

```bash
docker compose down
```

---

## 📡 API Reference

### `POST /upload-documents`

Upload PDF/TXT/MD files for ingestion.

```bash
curl -X POST http://localhost:8000/upload-documents \
  -F "files=@report.pdf" \
  -F "files=@policy.txt"
```

**Response:**
```json
{
  "message": "Ingestion complete. 2 file(s) processed.",
  "processed": ["report.pdf", "policy.txt"],
  "skipped": [],
  "failed": [],
  "total_chunks": 47
}
```

---

### `POST /query`

Send a question and receive a grounded answer.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What were the Q4 revenue figures?",
    "session_id": "user-session-123",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "answer": "According to [Source 1: report.pdf, page 4], Q4 revenue was $10.2M, representing 23% YoY growth.",
  "session_id": "user-session-123",
  "sources": ["report.pdf"],
  "retrieval_metrics": {
    "retrieved_count": 5,
    "avg_similarity_score": 0.847,
    "max_similarity_score": 0.921,
    "keyword_coverage": null
  },
  "response_metrics": {
    "context_coverage": 0.312,
    "response_length": 145,
    "has_sources_cited": true
  },
  "latency_ms": 1240.5
}
```

---

### `POST /query/stream`

Streaming SSE endpoint.

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main risks?", "session_id": "demo"}'
```

---

### Other Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | CPU, memory, uptime |
| `GET` | `/sessions` | List active sessions |
| `DELETE` | `/sessions/{id}` | Clear session memory |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc UI |

---

## 🧪 Example Queries

Upload an **annual report** PDF and try:

```
"What was the total revenue in FY2024?"
"What are the key risk factors mentioned?"
"Summarise the executive summary."
"Who are the board members listed in the document?"
"What is the company's expansion strategy for 2025?"
```

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `huggingface` |
| `OPENAI_API_KEY` | — | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `EMBEDDING_PROVIDER` | `huggingface` | `openai` or `huggingface` |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVAL_TOP_K` | `5` | Documents to retrieve |
| `USE_MMR` | `true` | Maximal Marginal Relevance |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.3` | Min similarity (0–1) |
| `TEMPERATURE` | `0.1` | LLM temperature |
| `MAX_TOKENS` | `1024` | Max response tokens |
| `MEMORY_WINDOW_K` | `10` | Chat turns to remember |

---

## 🧪 Running Tests

```bash
# From project root
pytest tests/ -v

# With coverage
pip install pytest-cov
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## ☁️ AWS / GCP Deployment

### AWS ECS (Fargate)

1. Push image to ECR: `aws ecr get-login-password | docker login --username AWS --password-stdin <ECR_URI>`
2. Tag & push: `docker tag rag-chatbot:latest <ECR_URI>/rag-chatbot:latest && docker push <ECR_URI>/rag-chatbot:latest`
3. Create ECS task definition with environment variables from AWS Secrets Manager
4. Mount EFS volume for `vector_store/` persistence
5. Use ALB load balancer with sticky sessions for multi-replica deployments

### GCP Cloud Run

```bash
gcloud run deploy rag-chatbot \
  --image gcr.io/$PROJECT/rag-chatbot:latest \
  --platform managed \
  --region us-central1 \
  --memory 2Gi \
  --cpu 2 \
  --set-env-vars "OPENAI_API_KEY=...,LLM_PROVIDER=openai"
```

> ⚠️ Cloud Run is **stateless** — mount a GCS FUSE bucket or use Firestore for vector store persistence.

---

## 📈 Evaluation & Optimization

| Metric | How to Improve |
|---|----|
| **Retrieval Score** | Increase `RETRIEVAL_TOP_K`, tune `CHUNK_SIZE` |
| **Response Latency** | Use `gpt-4o-mini` over `gpt-4o`, enable streaming |
| **Accuracy** | Lower `TEMPERATURE`, tighten `RETRIEVAL_SCORE_THRESHOLD` |
| **Diversity** | Enable `USE_MMR=true`, increase `MMR_FETCH_K` |
| **Memory** | Reduce `MEMORY_WINDOW_K`, use CPU embeddings |

---

## 📄 License

MIT License — see [LICENSE](LICENSE).
