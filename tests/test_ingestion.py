# tests/test_ingestion.py - Unit tests for ingestion pipeline

import os
import sys
import json
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

os.environ.setdefault("EMBEDDING_PROVIDER", "huggingface")
os.environ.setdefault("VECTOR_STORE_PATH", "/tmp/test_ingestion_store")
os.environ.setdefault("PROCESSED_FILES_LOG", "/tmp/test_processed.json")


class TestIngestion:
    def test_ingest_txt_file(self, tmp_path):
        from ingestion import ingest_documents

        f = tmp_path / "doc.txt"
        f.write_text(
            "This is a test document about artificial intelligence.\n\n"
            "Machine learning is a subset of AI.\n\n"
            "Deep learning uses neural networks to learn representations.",
            encoding="utf-8",
        )

        stats = ingest_documents([str(f)])
        assert "doc.txt" in stats["processed"] or "doc.txt" in stats["skipped"]
        assert stats["total_chunks"] >= 1

    def test_ingest_duplicate_skipped(self, tmp_path):
        from ingestion import ingest_documents

        f = tmp_path / "dup.txt"
        f.write_text("Duplicate content test.", encoding="utf-8")

        stats1 = ingest_documents([str(f)])
        stats2 = ingest_documents([str(f)])
        # Second call should skip
        assert "dup.txt" in stats2["skipped"]
        assert stats2["total_chunks"] == 0

    def test_ingest_unsupported_extension(self, tmp_path):
        from ingestion import ingest_documents

        f = tmp_path / "bad.xyz"
        f.write_bytes(b"bytes content")

        stats = ingest_documents([str(f)])
        assert len(stats["failed"]) == 1
        assert "bad.xyz" in stats["failed"][0]["file"]

    def test_vector_store_created(self, tmp_path):
        import shutil
        test_store = "/tmp/test_vstore_unit"
        if Path(test_store).exists():
            shutil.rmtree(test_store)

        os.environ["VECTOR_STORE_PATH"] = test_store

        from ingestion import ingest_documents
        f = tmp_path / "store_test.txt"
        f.write_text("Vector store creation test document with some real content.", encoding="utf-8")

        ingest_documents([str(f)])
        assert Path(test_store, "index.faiss").exists()


class TestRetrieval:
    def test_retrieve_returns_documents(self, tmp_path):
        import shutil
        test_store = "/tmp/test_retrieval_store"
        if Path(test_store).exists():
            shutil.rmtree(test_store)

        os.environ["VECTOR_STORE_PATH"] = test_store

        from ingestion import ingest_documents
        f = tmp_path / "retrieval_test.txt"
        f.write_text(
            "Q4 revenue was $10 million for FiscalYear 2024.\n\n"
            "Market risks include competition and regulatory changes.\n\n"
            "The company plans to expand to new markets in 2025.",
            encoding="utf-8",
        )
        ingest_documents([str(f)])

        from retrieval import retrieve_context, format_context
        docs, meta = retrieve_context("What was the Q4 revenue?", top_k=2)
        assert len(docs) >= 1
        context = format_context(docs)
        assert isinstance(context, str)
        assert len(context) > 0
