"""Simple retrieval evaluation for VoiceMemory.

Compares: vector-only vs hybrid vs hybrid+rerank.

Usage:
  python -m eval.run_eval <user_id> [questions_file]

Examples:
  python -m eval.run_eval <user_id>
  python -m eval.run_eval <user_id> eval/questions_no_diarization.json
  python -m eval.run_eval <user_id> eval/questions_diarization.json

Notes:
- Default questions file is eval/questions.json.
- gold_keywords are checked against retrieved chunk text (case-insensitive).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.retrieve.hybrid import hybrid_search
from app.retrieve.rerank import get_reranker, rerank_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "segments"


def load_questions(path: Path | None = None) -> list[dict]:
    questions_path = path or QUESTIONS_PATH
    return json.loads(questions_path.read_text(encoding="utf-8"))


def retrieve(question: str, embedder, collection, user_id: str, mode: str, reranker=None, top_k: int = 5) -> list[dict]:
    use_vector = mode in {"vector", "hybrid", "hybrid_rerank"}
    use_bm25 = mode in {"hybrid", "hybrid_rerank"}
    candidate_k = max(top_k * 4, 20)

    chunks = hybrid_search(
        question=question,
        embedder=embedder,
        collection=collection,
        top_k=candidate_k if mode == "hybrid_rerank" else top_k,
        candidate_k=candidate_k,
        use_vector=use_vector,
        use_bm25=use_bm25,
        user_id=user_id,
    )
    if mode == "hybrid_rerank":
        chunks = rerank_chunks(question, chunks, top_k=top_k, reranker=reranker)
    return chunks[:top_k]


def is_hit(chunks: list[dict], q: dict) -> bool:
    gold_rec = q.get("gold_recording_id")
    keywords = [k.lower() for k in q.get("gold_keywords", [])]

    for c in chunks:
        meta = c.get("metadata", {})
        text = (c.get("text") or "").lower()
        rec_ok = (not gold_rec) or (meta.get("recording_id") == gold_rec)
        kw_ok = (not keywords) or any(k in text for k in keywords)
        if rec_ok and kw_ok:
            return True
    return False


def reciprocal_rank(chunks: list[dict], q: dict) -> float:
    gold_rec = q.get("gold_recording_id")
    keywords = [k.lower() for k in q.get("gold_keywords", [])]
    for i, c in enumerate(chunks, start=1):
        meta = c.get("metadata", {})
        text = (c.get("text") or "").lower()
        rec_ok = (not gold_rec) or (meta.get("recording_id") == gold_rec)
        kw_ok = (not keywords) or any(k in text for k in keywords)
        if rec_ok and kw_ok:
            return 1.0 / i
    return 0.0


def evaluate_mode(questions: list[dict], embedder, collection, user_id: str, mode: str, reranker=None) -> dict:
    hits = 0
    rr_total = 0.0
    for q in questions:
        chunks = retrieve(q["question"], embedder, collection, user_id=user_id, mode=mode, reranker=reranker, top_k=5)
        hit = is_hit(chunks, q)
        # For "not found" questions, success means retrieval did NOT hit.
        success = (not hit) if q.get("expected_not_found") else hit
        rr = 0.0 if q.get("expected_not_found") else reciprocal_rank(chunks, q)
        hits += int(success)
        rr_total += rr
        label = "not_found_ok" if q.get("expected_not_found") else "hit"
        print(f"[{mode}] {q['id']}: {label}={success} rr={rr:.2f}")
    n = len(questions)
    return {
        "mode": mode,
        "questions": n,
        "hit_rate": (hits / n) if n else 0.0,
        "mrr": (rr_total / n) if n else 0.0,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m eval.run_eval <user_id> [questions_file]")
        sys.exit(1)

    user_id = sys.argv[1]
    questions_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else QUESTIONS_PATH
    if not questions_path.is_absolute():
        questions_path = PROJECT_ROOT / questions_path
    questions = load_questions(questions_path)
    if not questions:
        print(f"No questions found in {questions_path}")
        return
    print(f"Questions file: {questions_path}")

    # Guard against placeholder template.
    if any("REPLACE" in q.get("question", "") for q in questions):
        print(f"Please replace placeholder questions in {questions_path} with real questions first.")
        sys.exit(1)

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    print("Loading reranker...")
    reranker = get_reranker()

    modes = ["vector", "hybrid", "hybrid_rerank"]
    results = []
    for mode in modes:
        print(f"\n=== Evaluating: {mode} ===")
        results.append(evaluate_mode(questions, embedder, collection, user_id, mode, reranker=reranker))

    print("\n=== Summary ===")
    print(f"{'Mode':<15} {'Hit Rate':<10} {'MRR':<10}")
    for r in results:
        print(f"{r['mode']:<15} {r['hit_rate']:<10.2%} {r['mrr']:<10.3f}")


if __name__ == "__main__":
    main()
