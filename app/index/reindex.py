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

from app.config import EMBEDDING_MODEL_NAME, USERS_DIR
from app.embed import get_embedder
from app.index.store import get_store, index_chunks
from app.storage import ensure_local, list_files


def _candidate_user_ids(user_id: str | None) -> list[str]:
    if user_id:
        return [user_id]
    if not USERS_DIR.exists():
        return []
    return sorted(p.name for p in USERS_DIR.iterdir() if p.is_dir())


def load_chunks(user_id: str | None = None) -> tuple[int, list[dict]]:
    chunks: list[dict] = []
    used = 0

    for uid in _candidate_user_ids(user_id):
        names = list_files(uid, "chunks")
        # Fallback to local glob when storage listing is empty.
        if not names:
            local_dir = USERS_DIR / uid / "chunks"
            if local_dir.exists():
                names = sorted(p.name for p in local_dir.glob("*.chunks.json"))

        for name in names:
            name = str(name)
            if not name.endswith(".chunks.json"):
                continue
            path = ensure_local(uid, "chunks", name)
            if path is None:
                local_path = USERS_DIR / uid / "chunks" / name
                path = local_path if local_path.exists() else None
            if path is None or not path.exists():
                print(f"  skip missing: {uid}/{name}")
                continue

            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                continue

            for chunk in data:
                chunk.setdefault("metadata", {})["user_id"] = uid
                chunk["user_id"] = uid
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

    if not user_id and not USERS_DIR.exists():
        # No local folder; still allow storage-backed reindex when a user_id is given.
        print(f"No local user data folder: {USERS_DIR}")

    files, chunks = load_chunks(user_id)
    if not chunks:
        print("No chunk files found.")
        return

    print(f"Chunk files: {files} | chunks: {len(chunks)}")

    store = get_store()
    print(f"Vector store: {getattr(store, 'name', 'chroma')}")

    embedder = get_embedder()
    print(f"Embedding backend: {getattr(embedder, 'name', 'unknown')} ({EMBEDDING_MODEL_NAME})")
    index_chunks(chunks, embedder, store)

    if hasattr(store, "count"):
        print(f"Rows in store: {store.count()}")
    print("Reindex complete.")


if __name__ == "__main__":
    main()
