"""Simple CLI to ask questions over indexed voice transcripts (Step 6).

Usage:
  python -m app.ask "What happened at the canal?"
"""

from __future__ import annotations

import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.answer.llm import generate_answer
from app.answer.prompt import build_messages, format_timestamp
from app.retrieve.hybrid import hybrid_search
from app.retrieve.rerank import get_reranker, rerank_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "segments"


def retrieve(question: str, n_results: int = 5, use_rerank: bool = True) -> list[dict]:
    """Retrieve top matching chunks using hybrid search + optional reranking."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    candidate_k = max(n_results * 4, 20)
    chunks = hybrid_search(
        question=question,
        embedder=embedder,
        collection=collection,
        top_k=candidate_k,
        candidate_k=candidate_k,
        use_vector=True,
        use_bm25=True,
    )

    if use_rerank and chunks:
        reranker = get_reranker()
        chunks = rerank_chunks(question, chunks, top_k=n_results, reranker=reranker)
    else:
        chunks = chunks[:n_results]

    return chunks


def print_citations(chunks: list[dict]) -> None:
    print("\nCitations:")
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        start = format_timestamp(meta["start"])
        end = format_timestamp(meta["end"])
        print(f"[{i}] {meta.get('recording_id')} ({start}-{end})  id={chunk['id']}")


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m app.ask "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:]).strip()
    print(f"Question: {question}\n")

    chunks = retrieve(question, n_results=5)
    if not chunks:
        print("No indexed chunks found. Run the indexing step first.")
        return

    print("Top retrieved chunks:")
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        print(
            f"  [{i}] {chunk['id']} ({format_timestamp(meta['start'])}-{format_timestamp(meta['end'])})"
        )

    messages = build_messages(question, chunks)
    answer = generate_answer(messages)

    print("\nAnswer:\n")
    print(answer)
    print_citations(chunks)


if __name__ == "__main__":
    main()
