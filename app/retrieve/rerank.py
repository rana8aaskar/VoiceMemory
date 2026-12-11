"""Rerank retrieved chunks with a cross-encoder for better precision."""

from __future__ import annotations

from sentence_transformers import CrossEncoder


RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL_NAME)


def rerank_chunks(
    question: str,
    chunks: list[dict],
    top_k: int = 5,
    reranker: CrossEncoder | None = None,
) -> list[dict]:
    """Rerank chunks by (question, chunk_text) relevance and return top_k."""
    if not chunks:
        return []

    model = reranker or get_reranker()
    pairs = [(question, c["text"]) for c in chunks]
    scores = model.predict(pairs)

    scored = []
    for chunk, score in zip(chunks, scores):
        item = dict(chunk)
        item["rerank_score"] = float(score)
        scored.append(item)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]
