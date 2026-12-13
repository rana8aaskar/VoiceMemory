"""Rebuild the vector index from saved chunk JSON files.

Usage:
  python -m app.index.reindex                 # all users
  python -m app.index.reindex <user_id>       # one user

This reads ``$DATA_DIR/users/<user_id>/chunks/*.chunks.json`` and writes
embeddings into whichever vector store is active (pgvector when
DATABASE_URL is set, otherwise Chroma). Useful after switching backends.
"""

from __future__ import annotations

import json
import sys

from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL_NAME, USERS_DIR
from app.index.store import get_store, index_chunks


def load_chunks(user_id: str | None = None) -> tuple[int, list[dict]]:
    pattern = "*/chunks/*.chunks.json"
    files = sorted(USERS_DIR.glob(pattern))
    chunks: list[dict] = []
    used = 0

    for path in files:
        file_user_id = path.parents[1].name  # .../users/<user_id>/chunks/file.json
        if user_id and file_user_id != user_id:
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue

        for chunk in data:
            chunk.setdefault("metadata", {})["user_id"] = file_user_id
            chunk["user_id"] = file_user_id
        chunks.extend(data)
        used += 1

    return used, chunks


def main() -> None:
    if len(sys.argv) >= 3:
        print("Usage: python -m app.index.reindex [user_id]")
        sys.exit(1)

    user_id = sys.argv[1] if len(sys.argv) == 2 else None
    if user_id:
        print(f"User filter: {user_id}")

    if not USERS_DIR.exists():
        print(f"No user data folder: {USERS_DIR}")
        return

    files, chunks = load_chunks(user_id)
    if not chunks:
        print("No chunk files found.")
        return

    print(f"Chunk files: {files} | chunks: {len(chunks)}")

    store = get_store()
    print(f"Vector store: {getattr(store, 'name', 'chroma')}")

    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    index_chunks(chunks, embedder, store)

    if hasattr(store, "count"):
        print(f"Rows in store: {store.count()}")
    print("Reindex complete.")


if __name__ == "__main__":
    main()
