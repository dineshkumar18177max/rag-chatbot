"""
llm.py - LLM orchestration layer for RAG chatbot.

Handles: prompt engineering, chat history memory, streaming, and response generation.
"""

import os
import logging
import time
from typing import List, Dict, Any, AsyncIterator, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_openai import ChatOpenAI
from langchain_community.llms import HuggingFaceHub

# Note: Memory moved around. Using a simple list-based memory for stability if standard memory fails.
from langchain_core.chat_history import InMemoryChatMessageHistory

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")                   # "openai" | "huggingface"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HUGGINGFACE_REPO = os.getenv("HUGGINGFACE_REPO_ID", "mistralai/Mistral-7B-Instruct-v0.3")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
MEMORY_WINDOW_K = int(os.getenv("MEMORY_WINDOW_K", "10"))  # # of past turns kept

# Per-session history store
_SESSION_HISTORIES: Dict[str, InMemoryChatMessageHistory] = {}

# ──────────────────────────────────────────────
# System prompt
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are a precise, enterprise-grade AI assistant.
Your answers are grounded EXCLUSIVELY in the provided context.

Rules:
1. Answer ONLY based on the context below. Do NOT use prior knowledge.
2. If the context does not contain enough information, say:
   "I don't have enough information in the uploaded documents to answer this."
3. Always cite the source document (e.g., [Source 1: document.pdf]) when relevant.
4. Be concise, accurate, and professional.
5. Never fabricate facts, names, numbers, or dates.

Context:
{context}
"""

# ──────────────────────────────────────────────
# LLM Factory
# ──────────────────────────────────────────────
def _build_llm(streaming: bool = False):
    """Instantiate the configured LLM."""
    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise EnvironmentError("OPENAI_API_KEY is not set.")
        logger.info("Using OpenAI LLM: %s (streaming=%s)", OPENAI_MODEL, streaming)
        return ChatOpenAI(
            model=OPENAI_MODEL,
            openai_api_key=OPENAI_API_KEY,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            streaming=streaming,
            callbacks=[StreamingStdOutCallbackHandler()] if streaming else [],
        )
    elif LLM_PROVIDER == "huggingface":
        if not HUGGINGFACE_API_KEY:
            raise EnvironmentError("HUGGINGFACEHUB_API_TOKEN is not set.")
        logger.info("Using HuggingFace Hub LLM: %s", HUGGINGFACE_REPO)
        return HuggingFaceHub(
            repo_id=HUGGINGFACE_REPO,
            huggingfacehub_api_token=HUGGINGFACE_API_KEY,
            model_kwargs={
                "temperature": TEMPERATURE,
                "max_new_tokens": MAX_TOKENS,
            },
        )
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: '{LLM_PROVIDER}'. Choose 'openai' or 'huggingface'.")


# ──────────────────────────────────────────────
# Memory management
# ──────────────────────────────────────────────
def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Return (or create) a conversation history for a given session."""
    if session_id not in _SESSION_HISTORIES:
        _SESSION_HISTORIES[session_id] = InMemoryChatMessageHistory()
        logger.debug("Created new history for session: %s", session_id)
    return _SESSION_HISTORIES[session_id]


def clear_session_memory(session_id: str) -> None:
    """Clear the conversation history for a session."""
    if session_id in _SESSION_HISTORIES:
        del _SESSION_HISTORIES[session_id]
        logger.info("Cleared memory for session: %s", session_id)


def get_all_sessions() -> List[str]:
    """Return list of active session IDs."""
    return list(_SESSION_HISTORIES.keys())


# ──────────────────────────────────────────────
# Core generation
# ──────────────────────────────────────────────
def generate_response(
    query: str,
    context: str,
    session_id: str = "default",
    *,
    streaming: bool = False,
) -> Dict[str, Any]:
    """
    Generate a grounded response using the LLM.
    """
    t0 = time.perf_counter()
    history = get_session_history(session_id)
    llm = _build_llm(streaming=streaming)

    # Manual windowing for history
    past_messages = history.messages[-(MEMORY_WINDOW_K * 2):]

    # Build prompt
    system_msg = SystemMessage(content=SYSTEM_PROMPT.format(context=context))
    messages = [system_msg] + past_messages + [HumanMessage(content=query)]

    logger.debug(
        "Generating response | session=%s | history_turns=%d | context_len=%d",
        session_id, len(past_messages) // 2, len(context),
    )

    response = llm.invoke(messages)
    answer = response.content if hasattr(response, "content") else str(response)

    # Persist to history
    history.add_user_message(query)
    history.add_ai_message(answer)

    elapsed = time.perf_counter() - t0

    result = {
        "answer": answer,
        "session_id": session_id,
        "latency_ms": round(elapsed * 1000, 2),
        "history_turns": len(past_messages) // 2,
    }
    logger.info(
        "Response generated in %.0f ms for session=%s", elapsed * 1000, session_id
    )
    return result


async def stream_response(
    query: str,
    context: str,
    session_id: str = "default",
) -> AsyncIterator[str]:
    """
    Async generator that yields LLM tokens for server-sent events streaming.
    """
    from langchain_core.callbacks import AsyncIteratorCallbackHandler
    import asyncio

    callback = AsyncIteratorCallbackHandler()
    history = get_session_history(session_id)
    past_messages = history.messages[-(MEMORY_WINDOW_K * 2):]

    llm = ChatOpenAI(
        model=OPENAI_MODEL,
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        streaming=True,
        callbacks=[callback],
    )

    system_msg = SystemMessage(content=SYSTEM_PROMPT.format(context=context))
    messages = [system_msg] + past_messages + [HumanMessage(content=query)]

    full_response = []

    # Run LLM invocation in background
    task = asyncio.create_task(
        llm.ainvoke(messages)
    )

    async for token in callback.aiter():
        full_response.append(token)
        yield token

    await task
    answer = "".join(full_response)

    # Persist to history after streaming
    history.add_user_message(query)
    history.add_ai_message(answer)
    logger.info("Streaming complete for session=%s (%d chars)", session_id, len(answer))


# ──────────────────────────────────────────────
# Evaluation: response quality scoring
# ──────────────────────────────────────────────
def score_response(answer: str, context: str, query: str) -> Dict[str, Any]:
    """
    Heuristic response quality scoring.
    """
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())
    overlap = answer_words & context_words
    coverage = len(overlap) / max(len(answer_words), 1)

    return {
        "context_coverage": round(coverage, 4),
        "response_length": len(answer),
        "has_sources_cited": "[Source" in answer,
        "query_length": len(query),
    }
