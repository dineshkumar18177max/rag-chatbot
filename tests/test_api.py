# tests/test_api.py - Integration tests for the RAG API

import os
import sys
import pytest
import asyncio
from pathlib import Path

# Ensure src/ is on path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport

# Set test env vars before importing app
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("EMBEDDING_PROVIDER", "huggingface")
os.environ.setdefault("VECTOR_STORE_PATH", "/tmp/test_vector_store")

from api import app

client = TestClient(app)


# ── Health ────────────────────────────────────────────────────────────────────
class TestHealth:
    def test_health_returns_ok(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert data["uptime_seconds"] >= 0


# ── Ingestion ─────────────────────────────────────────────────────────────────
class TestUpload:
    def test_upload_no_files(self):
        response = client.post("/upload-documents")
        assert response.status_code == 422  # validation error

    def test_upload_unsupported_type(self, tmp_path):
        f = tmp_path / "test.docx"
        f.write_bytes(b"dummy content")
        with open(f, "rb") as fp:
            response = client.post(
                "/upload-documents",
                files=[("files", ("test.docx", fp, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))],
            )
        assert response.status_code == 415

    def test_upload_valid_txt(self, tmp_path):
        f = tmp_path / "sample.txt"
        f.write_text(
            "This is a sample enterprise document.\n\n"
            "It contains information about our Q4 revenue which was $10M.\n\n"
            "Our key risks include market saturation and regulatory changes.",
            encoding="utf-8",
        )
        with open(f, "rb") as fp:
            response = client.post(
                "/upload-documents",
                files=[("files", ("sample.txt", fp, "text/plain"))],
            )
        assert response.status_code == 200
        data = response.json()
        assert "sample.txt" in data["processed"] or "sample.txt" in data["skipped"]
        assert data["total_chunks"] >= 0


# ── Query ─────────────────────────────────────────────────────────────────────
class TestQuery:
    def test_query_empty_store(self):
        """Should return 404 if no documents are in the vector store."""
        import shutil
        test_store = Path("/tmp/test_vector_store")
        if test_store.exists():
            shutil.rmtree(test_store)

        response = client.post(
            "/query",
            json={"query": "What is in the documents?"},
        )
        assert response.status_code == 404

    def test_query_validation_empty_string(self):
        response = client.post("/query", json={"query": ""})
        assert response.status_code == 422

    def test_query_validation_too_long(self):
        response = client.post("/query", json={"query": "x" * 2001})
        assert response.status_code == 422


# ── Sessions ─────────────────────────────────────────────────────────────────
class TestSessions:
    def test_list_sessions(self):
        response = client.get("/sessions")
        assert response.status_code == 200
        assert "active_sessions" in response.json()

    def test_delete_nonexistent_session(self):
        response = client.delete("/sessions/nonexistent-session-id")
        assert response.status_code == 200  # graceful no-op


# ── Metrics ───────────────────────────────────────────────────────────────────
class TestMetrics:
    def test_metrics_endpoint(self):
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "uptime_seconds" in data
        assert "memory_usage_mb" in data
        assert "active_sessions" in data
