"""Delete a recording from all local project places (user-scoped).

Usage:
  python -m app.delete_recording <user_id> <recording_id> [more_ids...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import chromadb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION_NAME = "segments"


def _user_dirs(user_id: str) -> dict[str, Path]:
    base = DATA_DIR / "users" / user_id
    return {
        "raw": base / "raw",
        "transcripts": base / "transcripts",
        "chunks": base / "chunks",
    }


def delete_files_for_recording(recording_id: str, user_id: str) -> list[Path]:
    """Delete raw/transcript/chunk files matching a recording id for one user."""
    deleted: list[Path] = []
    dirs = _user_dirs(user_id)

    for p in dirs["raw"].glob(f"{recording_id}.*"):
        if p.is_file():
            p.unlink()
            deleted.append(p)

    transcript = dirs["transcripts"] / f"{recording_id}.json"
    if transcript.exists():
        transcript.unlink()
        deleted.append(transcript)

    chunks = dirs["chunks"] / f"{recording_id}.chunks.json"
    if chunks.exists():
        chunks.unlink()
        deleted.append(chunks)

    return deleted


def delete_from_chroma(recording_id: str, user_id: str) -> int:
    """Delete vectors for a recording_id from Chroma for one user."""
    if not CHROMA_DIR.exists():
        return 0

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    where = {"$and": [{"recording_id": recording_id}, {"user_id": user_id}]}
    existing = collection.get(where=where, include=[])
    ids = existing.get("ids", [])

    if ids:
        collection.delete(where=where)
    return len(ids)


def main() -> None:
    if len(sys.argv) < 3:
        print('Usage: python -m app.delete_recording <user_id> "recording_id" ["another_id" ...]')
        sys.exit(1)

    user_id = sys.argv[1]
    recording_ids = sys.argv[2:]

    print(f"User: {user_id}")
    print("Deleting recordings (in queue):")
    for rid in recording_ids:
        print(f"- {rid}")

    for recording_id in recording_ids:
        print(f"\n=== {recording_id} ===")
        deleted_files = delete_files_for_recording(recording_id, user_id)
        if deleted_files:
            print("Deleted files:")
            for p in deleted_files:
                print(f"  - {p}")
        else:
            print("No matching files found.")

        deleted_count = delete_from_chroma(recording_id, user_id)
        print(f"Deleted from Chroma: {deleted_count} vector(s)")

    print("\nDone.")


if __name__ == "__main__":
    main()
