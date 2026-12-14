"""Rerank retrieved chunks with a cross-encoder for better precision."""

from __future__ import annotations

import os


RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL_NAME)


def rerank_chunks(
    question: str,
    chunks: list[dict],
    top_k: int = 5,
    reranker=None,
) -> list[dict]:
    """Rerank chunks by (question, chunk_text) relevance and return top_k."""
    if not chunks:
        return []

    model = reranker
    if model is None:
        # In cloud-backend mode, avoid loading a local cross-encoder by default.
        backend = (os.getenv("EMBEDDING_BACKEND") or "local").strip().lower()
        if backend in {"hf", "openai"}:
            return chunks[:top_k]
        model = get_reranker()

    pairs = [(question, c["text"]) for c in chunks]
    scores = model.predict(pairs)

    scored = []
    for chunk, score in zip(chunks, scores):
        item = dict(chunk)
        item["rerank_score"] = float(score)
        scored.append(item)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]
