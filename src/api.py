"""
api.py - FastAPI application for the RAG chatbot.

Endpoints:
    POST /upload-documents   → ingest PDFs and TXTs into vector store
    POST /query              → RAG query with optional streaming
    GET  /query/stream       → SSE streaming endpoint
    GET  /sessions/{id}      → get or clear session history
    DELETE /sessions/{id}    → clear session memory
    GET  /health             → health check
    GET  /metrics            → system metrics
"""

import os
import sys
import uuid
import logging
import tempfile
import time
import json
from pathlib import Path
from typing import List, Optional, AsyncIterator

import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Depends
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field

# Ensure src/ is on path when running from project root
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from ingestion import ingest_documents
from retrieval import retrieve_context, format_context, compute_retrieval_metrics
from llm import (
    generate_response,
    stream_response,
    clear_session_memory,
    get_all_sessions,
    score_response,
)

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot API",
    description="Production-ready Retrieval-Augmented Generation API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# GZIP compression for large responses
app.add_middleware(GZipMiddleware, minimum_size=1000)

# ──────────────────────────────────────────────
# Request / Response models
# ──────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    session_id: Optional[str] = Field(None, description="Session ID for memory continuity")
    top_k: int = Field(5, ge=1, le=20, description="Number of documents to retrieve")
    stream: bool = Field(False, description="Enable SSE streaming")
    include_sources: bool = Field(True, description="Include source citations in response")
    ground_truth_keywords: Optional[List[str]] = Field(
        None, description="Optional keywords for retrieval evaluation"
    )


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    sources: List[str]
    retrieval_metrics: dict
    response_metrics: dict
    latency_ms: float


class UploadResponse(BaseModel):
    message: str
    processed: List[str]
    skipped: List[str]
    failed: List[dict]
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float


# ──────────────────────────────────────────────
# Startup tracking
# ──────────────────────────────────────────────
_START_TIME = time.time()


# ──────────────────────────────────────────────
# Upload endpoint
# ──────────────────────────────────────────────
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))


@app.post(
    "/upload-documents",
    response_model=UploadResponse,
    summary="Upload and ingest documents into vector store",
    tags=["Ingestion"],
)
async def upload_documents(
    files: List[UploadFile] = File(..., description="PDF or TXT files to ingest"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Upload PDF / TXT / Markdown files and ingest them into the FAISS vector store.
    Duplicate files (by content hash) are automatically skipped.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    saved_paths = []
    tmpdir = tempfile.mkdtemp()

    for upload in files:
        ext = Path(upload.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
            )

        content = await upload.read()
        size_mb = len(content) / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            raise HTTPException(
                status_code=413,
                detail=f"File '{upload.filename}' ({size_mb:.1f} MB) exceeds {MAX_FILE_SIZE_MB} MB limit.",
            )

        dest = Path(tmpdir) / upload.filename
        dest.write_bytes(content)
        saved_paths.append(str(dest))
        logger.info("Received file: %s (%.2f MB)", upload.filename, size_mb)

    try:
        stats = ingest_documents(saved_paths)
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(exc)}")

    return UploadResponse(
        message=f"Ingestion complete. {len(stats['processed'])} file(s) processed.",
        processed=stats["processed"],
        skipped=stats["skipped"],
        failed=stats["failed"],
        total_chunks=stats["total_chunks"],
    )


# ──────────────────────────────────────────────
# Query endpoint (non-streaming)
# ──────────────────────────────────────────────
@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question over uploaded documents",
    tags=["RAG"],
)
async def query_documents(request: QueryRequest):
    """
    Semantic search + LLM generation with chat memory.
    Set `stream=true` in the body (redirects to SSE internally).
    """
    t0 = time.perf_counter()
    session_id = request.session_id or str(uuid.uuid4())

    # ── Retrieve ──
    try:
        docs, ret_meta = retrieve_context(
            request.query,
            top_k=request.top_k,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Retrieval error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Retrieval error: {str(exc)}")

    context = format_context(docs)

    # ── Generate ──
    try:
        result = generate_response(
            request.query,
            context,
            session_id=session_id,
            streaming=False,
        )
    except Exception as exc:
        logger.error("Generation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"LLM error: {str(exc)}")

    # ── Evaluate ──
    ret_metrics = compute_retrieval_metrics(
        docs,
        ret_meta["scores"],
        request.ground_truth_keywords,
    )
    resp_metrics = score_response(result["answer"], context, request.query)

    total_latency = round((time.perf_counter() - t0) * 1000, 2)

    logger.info(
        "Query complete | session=%s | latency=%.0f ms | retrieval=%.3f",
        session_id, total_latency, ret_metrics["avg_similarity_score"],
    )

    return QueryResponse(
        answer=result["answer"],
        session_id=session_id,
        sources=ret_meta["sources"],
        retrieval_metrics=ret_metrics,
        response_metrics=resp_metrics,
        latency_ms=total_latency,
    )


# ──────────────────────────────────────────────
# Streaming endpoint (SSE)
# ──────────────────────────────────────────────
@app.post(
    "/query/stream",
    summary="Stream RAG response via Server-Sent Events",
    tags=["RAG"],
    response_class=StreamingResponse,
)
async def query_stream(request: QueryRequest):
    """
    SSE streaming endpoint. Connect with EventSource or curl --no-buffer.

    Each event: `data: <token>\\n\\n`
    Final event: `data: [DONE]\\n\\n`
    """
    session_id = request.session_id or str(uuid.uuid4())

    try:
        docs, ret_meta = retrieve_context(request.query, top_k=request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    context = format_context(docs)

    async def event_generator() -> AsyncIterator[str]:
        # Send session info first
        yield f"data: {json.dumps({'session_id': session_id, 'sources': ret_meta['sources']})}\n\n"
        async for token in stream_response(request.query, context, session_id):
            yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ──────────────────────────────────────────────
# Session management
# ──────────────────────────────────────────────
@app.get("/sessions", summary="List active sessions", tags=["Sessions"])
async def list_sessions():
    sessions = get_all_sessions()
    return {"active_sessions": sessions, "count": len(sessions)}


@app.delete("/sessions/{session_id}", summary="Clear session memory", tags=["Sessions"])
async def delete_session(session_id: str):
    clear_session_memory(session_id)
    return {"message": f"Session '{session_id}' cleared."}


# ──────────────────────────────────────────────
# Health & metrics
# ──────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime_seconds=round(time.time() - _START_TIME, 1),
    )


@app.get("/metrics", tags=["System"])
async def metrics():
    import psutil
    proc = psutil.Process(os.getpid())
    return {
        "uptime_seconds": round(time.time() - _START_TIME, 1),
        "active_sessions": len(get_all_sessions()),
        "memory_usage_mb": round(proc.memory_info().rss / 1024 / 1024, 2),
        "cpu_percent": proc.cpu_percent(interval=0.1),
        "vector_store_exists": Path(os.getenv("VECTOR_STORE_PATH", "vector_store")).exists(),
    }


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    reload = os.getenv("RELOAD", "false").lower() == "true"
    uvicorn.run(
        "api:app",
        host=host,
        port=port,
        reload=reload,
        log_level=LOG_LEVEL.lower(),
    )
