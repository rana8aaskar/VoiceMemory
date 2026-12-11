"""Embed chunks and store/query them in ChromaDB.

Step 4/5 goal:
- convert chunk text into vectors (embeddings)
- store vectors + metadata in a vector DB (Chroma)
- query by meaning and get the most similar chunks
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"

# Small, fast local embedding model (good CPU default for this project).
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "segments"


def load_all_chunks() -> list[dict]:
    chunk_files = sorted(CHUNKS_DIR.glob("*.chunks.json"))
    chunks: list[dict] = []
    for path in chunk_files:
        chunks.extend(json.loads(path.read_text(encoding="utf-8")))
    return chunks


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def index_chunks(chunks: list[dict], embedder: SentenceTransformer, collection) -> None:
    if not chunks:
        print("No chunks to index.")
        return

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = []
    for c in chunks:
        meta = {
            "recording_id": c["recording_id"],
            "start": float(c["start"]),
            "end": float(c["end"]),
            "recorded_ts": int(c["recorded_ts"]) if str(c.get("recorded_ts", "")).isdigit() else 0,
            "title": c.get("title", c["recording_id"]),
        }
        if c.get("recorded_at"):
            meta["recorded_at"] = str(c["recorded_at"])
        if c.get("speakers"):
            meta["speakers"] = c["speakers"]
        # Preserve user_id (needed for multi-user isolation) and any extra metadata.
        extra = c.get("metadata", {})
        if isinstance(extra, dict):
            for k, v in extra.items():
                if v is not None and k not in meta:
                    meta[k] = v
        if c.get("user_id") and "user_id" not in meta:
            meta["user_id"] = c["user_id"]
        metadatas.append(meta)

    print(f"Embedding {len(texts)} chunks...")
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()

    # For a simple rebuild during learning, delete existing IDs then add fresh ones.
    existing = collection.get(ids=ids)
    existing_ids = existing.get("ids", [])
    if existing_ids:
        collection.delete(ids=existing_ids)

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Indexed {len(ids)} chunks into Chroma collection '{COLLECTION_NAME}'.")


def query_chunks(question: str, embedder: SentenceTransformer, collection, n_results: int = 5) -> None:
    q_emb = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    print(f"\nQuestion: {question}\n")
    for i in range(len(results["ids"][0])):
        chunk_id = results["ids"][0][i]
        meta = results["metadatas"][0][i]
        doc = results["documents"][0][i]
        dist = results["distances"][0][i]
        print(f"[{i+1}] {chunk_id} (distance={dist:.4f})")
        print(f"    recording={meta['recording_id']} start={meta['start']} end={meta['end']}")
        print(f"    {doc[:180]}...")
        print()


def main() -> None:
    chunks = load_all_chunks()
    if not chunks:
        print(f"No chunk files found in {CHUNKS_DIR}")
        return

    print(f"Loaded {len(chunks)} chunks.")
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    collection = get_collection()
    index_chunks(chunks, embedder, collection)

    # Quick sanity-check query (change this to your own question).
    sample_question = "What did the narrator see by the canal at 10 o'clock?"
    query_chunks(sample_question, embedder, collection, n_results=3)


if __name__ == "__main__":
    main()
