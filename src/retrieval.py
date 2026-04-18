"""
retrieval.py - Semantic search and context retrieval for RAG pipeline.

Handles: vector similarity search, MMR re-ranking, retrieval scoring.
"""

import os
import logging
import time
from typing import List, Tuple, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from ingestion import get_vector_store

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.3"))
USE_MMR = os.getenv("USE_MMR", "true").lower() == "true"
MMR_FETCH_K = int(os.getenv("MMR_FETCH_K", "20"))
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.7"))  # balance relevance vs diversity


# ──────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────
def retrieve_context(
    query: str,
    *,
    top_k: int = TOP_K,
    score_threshold: float = RETRIEVAL_SCORE_THRESHOLD,
    use_mmr: bool = USE_MMR,
    vector_store: Optional[FAISS] = None,
) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Retrieve the most relevant document chunks for a query.

    Args:
        query: User query string.
        top_k: Number of chunks to return.
        score_threshold: Minimum similarity score (0–1). Lower = more permissive.
        use_mmr: Use Maximal Marginal Relevance to reduce redundancy.
        vector_store: Optional pre-loaded FAISS store (avoids disk I/O on every call).

    Returns:
        (documents, metadata) – list of relevant chunks and retrieval stats.
    """
    t0 = time.perf_counter()

    if vector_store is None:
        vector_store = get_vector_store()

    metadata: Dict[str, Any] = {
        "query": query,
        "top_k": top_k,
        "strategy": "MMR" if use_mmr else "similarity",
        "score_threshold": score_threshold,
    }

    if use_mmr:
        docs = vector_store.max_marginal_relevance_search(
            query,
            k=top_k,
            fetch_k=MMR_FETCH_K,
            lambda_mult=MMR_LAMBDA,
        )
        # MMR doesn't surface scores natively; we compute them separately
        scored_docs = vector_store.similarity_search_with_score(query, k=top_k)
        score_map = {d.page_content[:100]: s for d, s in scored_docs}
        scores = [score_map.get(d.page_content[:100], 0.0) for d in docs]
    else:
        scored_pairs = vector_store.similarity_search_with_score(query, k=top_k)
        docs = [d for d, _ in scored_pairs]
        scores = [float(s) for _, s in scored_pairs]

    # Filter by threshold (FAISS returns L2 distance; lower = better)
    # Convert to cosine-like score if embeddings are normalised (they are)
    filtered_pairs = [
        (doc, score)
        for doc, score in zip(docs, scores)
        if score >= score_threshold
    ]

    if not filtered_pairs:
        logger.warning(
            "No documents met score threshold %.2f for query: '%s'",
            score_threshold,
            query,
        )
        # Return top result anyway, but flag low confidence
        if docs:
            filtered_pairs = [(docs[0], scores[0])]
            metadata["low_confidence"] = True

    final_docs = [d for d, _ in filtered_pairs]
    final_scores = [s for _, s in filtered_pairs]

    elapsed = time.perf_counter() - t0

    metadata.update(
        {
            "retrieved_count": len(final_docs),
            "scores": final_scores,
            "avg_score": sum(final_scores) / max(len(final_scores), 1),
            "max_score": max(final_scores, default=0.0),
            "retrieval_latency_ms": round(elapsed * 1000, 2),
            "sources": list(
                {d.metadata.get("source_file", "unknown") for d in final_docs}
            ),
        }
    )

    logger.info(
        "Retrieved %d chunks in %.0f ms (avg_score=%.3f)",
        len(final_docs),
        elapsed * 1000,
        metadata["avg_score"],
    )

    return final_docs, metadata


# ──────────────────────────────────────────────
# Context formatting
# ──────────────────────────────────────────────
def format_context(documents: List[Document]) -> str:
    """
    Concatenate retrieved chunks into a single context string for the LLM.

    Each chunk is annotated with its source file and page number.
    """
    parts = []
    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "")
        header = f"[Source {i}: {source}" + (f", page {page}" if page else "") + "]"
        parts.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(parts)


# ──────────────────────────────────────────────
# Evaluation helpers
# ──────────────────────────────────────────────
def compute_retrieval_metrics(
    retrieved_docs: List[Document],
    scores: List[float],
    ground_truth_keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute retrieval quality metrics.

    Metrics:
        - avg_score: average similarity score
        - coverage: fraction of ground-truth keywords found in retrieved context
    """
    metrics: Dict[str, Any] = {
        "retrieved_count": len(retrieved_docs),
        "avg_similarity_score": round(sum(scores) / max(len(scores), 1), 4),
        "max_similarity_score": round(max(scores, default=0.0), 4),
        "min_similarity_score": round(min(scores, default=0.0), 4),
    }

    if ground_truth_keywords:
        combined_text = " ".join(d.page_content for d in retrieved_docs).lower()
        hits = sum(1 for kw in ground_truth_keywords if kw.lower() in combined_text)
        metrics["keyword_coverage"] = round(hits / max(len(ground_truth_keywords), 1), 4)

    return metrics
