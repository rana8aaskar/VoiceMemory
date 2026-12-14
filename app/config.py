"""Central configuration and storage paths.

Everything the app persists lives under one root: ``DATA_DIR``.

Why this exists:
- Locally, data lives in ``<project>/data``.
- On a server we often want a mounted volume (e.g. ``/data``) instead.
- Cloud storage (Supabase) will later replace some of these behind this module,
  so the rest of the code never hardcodes a path again.

Override with the ``DATA_DIR`` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


# Load .env before reading DATA_DIR, so the override is visible.
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Single root for all persisted data (db, chroma, per-user files).
DATA_DIR = Path(os.getenv("DATA_DIR") or (PROJECT_ROOT / "data")).expanduser().resolve()

# Derived paths (do not hardcode these anywhere else).
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "app.db"
USERS_DIR = DATA_DIR / "users"

# Legacy flat layout kept for old CLI scripts (chunk/transcribe/convert).
RAW_DIR = DATA_DIR / "raw"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
CHUNKS_DIR = DATA_DIR / "chunks"

EMBEDDING_BACKEND = (os.getenv("EMBEDDING_BACKEND") or "local").strip().lower()
EMBEDDING_MODEL_NAME = (
    os.getenv("EMBEDDING_MODEL_NAME")
    or ("text-embedding-3-small" if EMBEDDING_BACKEND == "openai" else "sentence-transformers/all-MiniLM-L6-v2")
)
# Vector dimensions must match the active embedder. OpenAI text-embedding-3-* = 1536.
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM") or (1536 if EMBEDDING_BACKEND == "openai" else 384))
COLLECTION_NAME = "segments"

# --- Cloud services (optional) ---
# DATABASE_URL: Postgres connection string (Supabase session pooler).
# When empty, the app falls back to local SQLite at DB_PATH.
DATABASE_URL = (os.getenv("DATABASE_URL") or "").strip() or None
SUPABASE_URL = (os.getenv("SUPABASE_URL") or "").strip() or None
SUPABASE_SERVICE_ROLE_KEY = (os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip() or None
SUPABASE_RECORDINGS_BUCKET = (os.getenv("SUPABASE_RECORDINGS_BUCKET") or "recordings").strip()
SUPABASE_ARTIFACTS_BUCKET = (os.getenv("SUPABASE_ARTIFACTS_BUCKET") or "artifacts").strip()


def user_dirs(user_id: str) -> dict[str, Path]:
    """Per-user storage folders for audio, transcripts, and chunks."""
    base = USERS_DIR / user_id
    return {
        "base": base,
        "raw": base / "raw",
        "transcripts": base / "transcripts",
        "chunks": base / "chunks",
    }


def ensure_data_dirs() -> None:
    """Create the core data folders (safe to call at startup)."""
    for path in (DATA_DIR, CHROMA_DIR, USERS_DIR):
        path.mkdir(parents=True, exist_ok=True)
