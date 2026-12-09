"""Hybrid retrieval: vector search (Chroma) + BM25 + Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    # Simple tokenizer (good enough to start). Can be improved later.
    return text.lower().split()


def _rrf_merge(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Merge ranked ID lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return scores


def _get_all_chunks(collection) -> list[dict]:
    """Fetch all stored chunks from Chroma (used for BM25 + metadata lookup)."""
    data = collection.get(include=["documents", "metadatas"])
    ids = data.get("ids", [])
    docs = data.get("documents", [])
    metas = data.get("metadatas", [])

    items = []
    for i in range(len(ids)):
        items.append(
            {
                "id": ids[i],
                "text": docs[i] or "",
                "metadata": metas[i] or {},
            }
        )
    return items


def hybrid_search(
    question: str,
    embedder,
    collection,
    top_k: int = 5,
    candidate_k: int = 20,
    use_vector: bool = True,
    use_bm25: bool = True,
) -> list[dict]:
    """Return top chunks using vector search, BM25, or hybrid RRF."""
    all_chunks = _get_all_chunks(collection)
    if not all_chunks:
        return []

    by_id = {c["id"]: c for c in all_chunks}
    rankings: list[list[str]] = []

    # 1) Vector search (Chroma)
    if use_vector:
        q_emb = embedder.encode([question]).tolist()
        v = collection.query(
            query_embeddings=q_emb,
            n_results=min(candidate_k, len(all_chunks)),
            include=["documents", "metadatas", "distances"],
        )
        v_ids = (v.get("ids") or [[]])[0]
        rankings.append(v_ids)

        # Ensure vector-returned docs are available (they should be).
        v_docs = (v.get("documents") or [[]])[0]
        v_metas = (v.get("metadatas") or [[]])[0]
        for i, doc_id in enumerate(v_ids):
            if doc_id not in by_id:
                by_id[doc_id] = {
                    "id": doc_id,
                    "text": v_docs[i] if i < len(v_docs) else "",
                    "metadata": v_metas[i] if i < len(v_metas) else {},
                }

    # 2) BM25 keyword search over all chunks
    if use_bm25:
        corpus_tokens = [_tokenize(c["text"]) for c in all_chunks]
        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(_tokenize(question))
        bm25_ranked = sorted(
            zip([c["id"] for c in all_chunks], scores),
            key=lambda x: x[1],
            reverse=True,
        )
        rankings.append([doc_id for doc_id, score in bm25_ranked[:candidate_k] if score > 0])

    # If only one ranking is active, return it directly.
    if len(rankings) == 1:
        ordered_ids = rankings[0][:top_k]
        return [{"id": doc_id, **by_id[doc_id]} for doc_id in ordered_ids if doc_id in by_id]

    # 3) Merge via RRF
    fused = _rrf_merge(rankings, k=60)
    ordered_ids = [doc_id for doc_id, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]]

    results = []
    for doc_id in ordered_ids:
        item = by_id.get(doc_id)
        if item:
            results.append({"id": doc_id, "text": item["text"], "metadata": item["metadata"], "rrf_score": fused.get(doc_id)})
    return results
