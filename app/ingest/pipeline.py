"""Simple ingestion pipeline: save audio -> convert -> transcribe -> chunk -> index."""

from __future__ import annotations

import json
from pathlib import Path

from app.index.store import index_chunks
from app.ingest.chunk import make_chunks
from app.ingest.convert import convert_for_transcription
from app.ingest.transcribe import transcribe_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def get_user_dirs(user_id: str) -> dict[str, Path]:
    base = DATA_DIR / "users" / user_id
    return {
        "base": base,
        "raw": base / "raw",
        "transcripts": base / "transcripts",
        "chunks": base / "chunks",
    }


def ingest_audio_file(
    input_path: Path,
    embedder,
    collection,
    user_id: str,
    language: str | None = None,
) -> dict:
    """Run the full ingestion pipeline for one audio file (user-scoped)."""
    dirs = get_user_dirs(user_id)
    for key in ("raw", "transcripts", "chunks"):
        dirs[key].mkdir(parents=True, exist_ok=True)

    recording_id = input_path.stem

    # 1) Create a small compressed copy for Groq transcription (avoids 25MB upload limit).
    transcribe_path = input_path
    temp_transcribe_path = None
    suffix = input_path.suffix.lower()
    if suffix == ".wav" or input_path.stat().st_size > 20 * 1024 * 1024:
        temp_transcribe_path = dirs["raw"] / f"{recording_id}.transcribe.mp3"
        convert_for_transcription(input_path, temp_transcribe_path)
        transcribe_path = temp_transcribe_path

    # 2) Transcribe (or reuse existing transcript)
    transcript_path = dirs["transcripts"] / f"{recording_id}.json"
    if transcript_path.exists():
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    else:
        try:
            transcript = transcribe_file(transcribe_path, language=language)
        finally:
            if temp_transcribe_path and temp_transcribe_path.exists():
                temp_transcribe_path.unlink()
        transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")

    # Cleanup temp file if transcript already existed
    if temp_transcribe_path and temp_transcribe_path.exists():
        temp_transcribe_path.unlink()

    # 3) Chunk
    recorded_ts = int(input_path.stat().st_mtime)
    chunks = make_chunks(transcript, recording_id=recording_id, recorded_ts=recorded_ts)
    for chunk in chunks:
        chunk.setdefault("metadata", {})["user_id"] = user_id
    chunks_path = dirs["chunks"] / f"{recording_id}.chunks.json"
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4) Index into Chroma
    index_chunks(chunks, embedder, collection)

    return {
        "recording_id": recording_id,
        "source_path": str(input_path),
        "transcript_path": str(transcript_path),
        "chunks_path": str(chunks_path),
        "num_segments": len(transcript.get("segments", [])),
        "num_chunks": len(chunks),
    }
