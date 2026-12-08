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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "segments"


def retrieve(question: str, n_results: int = 5) -> list[dict]:
    """Embed the question and retrieve top matching chunks from Chroma."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    q_emb = embedder.encode([question]).tolist()

    results = collection.query(
        query_embeddings=q_emb,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[dict] = []
    for i in range(len(results["ids"][0])):
        chunks.append(
            {
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )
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
