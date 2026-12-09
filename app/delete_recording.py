"""Delete a recording from all local project places.

Usage:
  python -m app.delete_recording "Reel - 01"
  python -m app.delete_recording "Reel - 01" "WhatsApp Audio 2026-12-08 at 19.33.23"

This removes matching files from:
- data/raw/
- data/transcripts/
- data/chunks/
and deletes vectors from ChromaDB (data/chroma).
"""

from __future__ import annotations

import sys
from pathlib import Path

import chromadb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION_NAME = "segments"


def delete_files_for_recording(recording_id: str) -> list[Path]:
    """Delete raw/transcript/chunk files matching a recording id (stem)."""
    deleted: list[Path] = []

    # Raw audio can have different extensions.
    for p in RAW_DIR.glob(f"{recording_id}.*"):
        if p.is_file():
            p.unlink()
            deleted.append(p)

    transcript = TRANSCRIPTS_DIR / f"{recording_id}.json"
    if transcript.exists():
        transcript.unlink()
        deleted.append(transcript)

    chunks = CHUNKS_DIR / f"{recording_id}.chunks.json"
    if chunks.exists():
        chunks.unlink()
        deleted.append(chunks)

    return deleted


def delete_from_chroma(recording_id: str) -> int:
    """Delete vectors for a recording_id from Chroma. Returns number deleted when available."""
    if not CHROMA_DIR.exists():
        return 0

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # Count matching records first (for visibility).
    existing = collection.get(where={"recording_id": recording_id}, include=[])
    ids = existing.get("ids", [])

    if ids:
        collection.delete(where={"recording_id": recording_id})
    return len(ids)


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m app.delete_recording "recording_id" ["another_id" ...]')
        sys.exit(1)

    recording_ids = sys.argv[1:]

    print("Deleting recordings (in queue):")
    for rid in recording_ids:
        print(f"- {rid}")

    for recording_id in recording_ids:
        print(f"\n=== {recording_id} ===")
        deleted_files = delete_files_for_recording(recording_id)
        if deleted_files:
            print("Deleted files:")
            for p in deleted_files:
                print(f"  - {p}")
        else:
            print("No matching files found in data/raw, data/transcripts, or data/chunks.")

        deleted_count = delete_from_chroma(recording_id)
        print(f"Deleted from Chroma: {deleted_count} vector(s)")

    print("\nDone.")


if __name__ == "__main__":
    main()
