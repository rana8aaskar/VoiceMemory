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


def _get_all_chunks(collection, user_id: str | None = None) -> list[dict]:
    """Fetch stored chunks from Chroma (used for BM25 + metadata lookup)."""
    where = {"user_id": user_id} if user_id else None
    data = collection.get(include=["documents", "metadatas"], where=where)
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


def _normalize_dt(value: str) -> str:
    # Accept "YYYY-MM-DDTHH:MM", "YYYY-MM-DD HH:MM", or date-only.
    return value.strip().replace(" ", "T")


def _recorded_dt(meta: dict) -> str | None:
    rec_at = meta.get("recorded_at")
    if rec_at:
        return _normalize_dt(str(rec_at))
    ts = meta.get("recorded_ts")
    if ts:
        try:
            import datetime as _dt
            return _dt.datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%dT%H:%M")
        except Exception:
            return None
    return None


def _in_date_range(meta: dict, date_from: str | None, date_to: str | None) -> bool:
    """Filter by recorded_at/recorded_ts. If interval is provided, keep only matches."""
    if not date_from and not date_to:
        return True

    value = _recorded_dt(meta)
    if not value:
        # Strict when user asked for an interval.
        return False

    start = _normalize_dt(date_from) if date_from else None
    end = _normalize_dt(date_to) if date_to else None

    # Date-only comparisons use day precision; datetime uses minute precision.
    value_day = value[:10]
    value_min = value[:16]

    if start:
        if len(start) == 10:
            if value_day < start:
                return False
        else:
            if value_min < start[:16]:
                return False
    if end:
        if len(end) == 10:
            if value_day > end:  # inclusive end day
                return False
        else:
            if value_min > end[:16]:
                return False
    return True


def hybrid_search(
    question: str,
    embedder,
    collection,
    top_k: int = 5,
    candidate_k: int = 20,
    use_vector: bool = True,
    use_bm25: bool = True,
    date_from: str | None = None,
    date_to: str | None = None,
    user_id: str | None = None,
) -> list[dict]:
    """Return top chunks using vector search, BM25, or hybrid RRF."""
    all_chunks = _get_all_chunks(collection, user_id=user_id)
    if date_from or date_to:
        all_chunks = [c for c in all_chunks if _in_date_range(c.get("metadata", {}), date_from, date_to)]
    if not all_chunks:
        return []

    by_id = {c["id"]: c for c in all_chunks}
    rankings: list[list[str]] = []

    # 1) Vector search (Chroma/pgvector)
    if use_vector:
        q_emb = embedder.encode([question])
        if hasattr(q_emb, "tolist"):
            q_emb = q_emb.tolist()
        # Fetch extra when date filters are active because some results may be filtered out.
        fetch_k = min(max(candidate_k, top_k) * 3 if (date_from or date_to) else candidate_k, len(all_chunks))
        where = {"user_id": user_id} if user_id else None
        v = collection.query(
            query_embeddings=q_emb,
            n_results=max(fetch_k, 1),
            include=["documents", "metadatas", "distances"],
            where=where,
        )
        v_ids = (v.get("ids") or [[]])[0]
        v_docs = (v.get("documents") or [[]])[0]
        v_metas = (v.get("metadatas") or [[]])[0]

        filtered_v_ids = []
        for i, doc_id in enumerate(v_ids):
            meta = v_metas[i] if i < len(v_metas) else {}
            if date_from or date_to:
                if not _in_date_range(meta, date_from, date_to):
                    continue
            # Ensure metadata/text available
            if doc_id not in by_id:
                by_id[doc_id] = {
                    "id": doc_id,
                    "text": v_docs[i] if i < len(v_docs) else "",
                    "metadata": meta,
                }
            filtered_v_ids.append(doc_id)
        rankings.append(filtered_v_ids[:candidate_k])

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
