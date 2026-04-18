"""
ingestion.py - Document ingestion pipeline for RAG chatbot.

Handles: PDF/TXT loading → chunking → embedding → vector store persistence.
"""

import os
import logging
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "vector_store")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")  # "openai" | "huggingface"
HUGGINGFACE_MODEL = os.getenv("HUGGINGFACE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
PROCESSED_FILES_LOG = os.getenv("PROCESSED_FILES_LOG", "processed_files.json")


# ──────────────────────────────────────────────
# Embeddings factory
# ──────────────────────────────────────────────
def get_embeddings():
    """Return the configured embedding model."""
    if EMBEDDING_PROVIDER == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set for OpenAI embeddings.")
        logger.info("Using OpenAI embeddings.")
        return OpenAIEmbeddings(openai_api_key=api_key)
    else:
        logger.info("Using HuggingFace embeddings: %s", HUGGINGFACE_MODEL)
        return HuggingFaceEmbeddings(
            model_name=HUGGINGFACE_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


# ──────────────────────────────────────────────
# File hashing (deduplication)
# ──────────────────────────────────────────────
def _file_hash(path: str) -> str:
    """Compute SHA-256 hash of a file for deduplication."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_processed_log() -> Dict[str, str]:
    if Path(PROCESSED_FILES_LOG).exists():
        with open(PROCESSED_FILES_LOG) as f:
            return json.load(f)
    return {}


def _save_processed_log(log: Dict[str, str]) -> None:
    with open(PROCESSED_FILES_LOG, "w") as f:
        json.dump(log, f, indent=2)


# ──────────────────────────────────────────────
# Document loaders
# ──────────────────────────────────────────────
def _load_document(file_path: str) -> List[Document]:
    """Load a single document based on extension."""
    ext = Path(file_path).suffix.lower()
    logger.info("Loading file: %s (type: %s)", file_path, ext)

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in {".txt", ".md"}:
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .txt, .md")

    docs = loader.load()
    # Add source metadata
    for doc in docs:
        doc.metadata["source_file"] = Path(file_path).name
    return docs


# ──────────────────────────────────────────────
# Chunking
# ──────────────────────────────────────────────
def _chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info("Created %d chunks from %d documents.", len(chunks), len(documents))
    return chunks


# ──────────────────────────────────────────────
# Vector store management
# ──────────────────────────────────────────────
def _load_vector_store(embeddings) -> Optional[FAISS]:
    """Load existing FAISS vector store if it exists."""
    index_path = Path(VECTOR_STORE_PATH)
    if (index_path / "index.faiss").exists():
        logger.info("Loading existing vector store from %s", VECTOR_STORE_PATH)
        return FAISS.load_local(
            VECTOR_STORE_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return None


def get_vector_store() -> FAISS:
    """
    Public helper: load the FAISS store (raises if not yet initialised).
    Called by retrieval.py and api.py.
    """
    embeddings = get_embeddings()
    store = _load_vector_store(embeddings)
    if store is None:
        raise RuntimeError(
            "Vector store is empty. Please upload documents first via /upload-documents."
        )
    return store


# ──────────────────────────────────────────────
# Main ingestion function
# ──────────────────────────────────────────────
def ingest_documents(
    file_paths: List[str],
    *,
    skip_duplicates: bool = True,
) -> Dict[str, Any]:
    """
    Full ingestion pipeline: load → chunk → embed → persist.

    Args:
        file_paths: Absolute paths to documents.
        skip_duplicates: Skip files already ingested (by content hash).

    Returns:
        Summary dict with counts and any skipped/failed files.
    """
    embeddings = get_embeddings()
    processed_log = _load_processed_log() if skip_duplicates else {}
    vector_store = _load_vector_store(embeddings)

    stats: Dict[str, Any] = {
        "processed": [],
        "skipped": [],
        "failed": [],
        "total_chunks": 0,
    }

    all_chunks: List[Document] = []

    for file_path in file_paths:
        try:
            file_hash = _file_hash(file_path)
            fname = Path(file_path).name

            if skip_duplicates and processed_log.get(fname) == file_hash:
                logger.info("Skipping already-processed file: %s", fname)
                stats["skipped"].append(fname)
                continue

            docs = _load_document(file_path)
            chunks = _chunk_documents(docs)
            all_chunks.extend(chunks)
            processed_log[fname] = file_hash
            stats["processed"].append(fname)
            logger.info("Ingested %s → %d chunks", fname, len(chunks))

        except Exception as exc:
            logger.error("Failed to ingest %s: %s", file_path, exc, exc_info=True)
            stats["failed"].append({"file": Path(file_path).name, "error": str(exc)})

    # Embed and add to vector store
    if all_chunks:
        if vector_store is None:
            vector_store = FAISS.from_documents(all_chunks, embeddings)
        else:
            vector_store.add_documents(all_chunks)

        vector_store.save_local(VECTOR_STORE_PATH)
        _save_processed_log(processed_log)
        stats["total_chunks"] = len(all_chunks)
        logger.info("Vector store saved to %s with %d new chunks.", VECTOR_STORE_PATH, len(all_chunks))

    return stats
