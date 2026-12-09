"""Simple ingestion pipeline: save audio -> convert -> transcribe -> chunk -> index."""

from __future__ import annotations

import json
from pathlib import Path

from app.index.store import index_chunks
from app.ingest.chunk import make_chunks
from app.ingest.convert import convert_to_wav
from app.ingest.transcribe import transcribe_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"


def ingest_audio_file(
    input_path: Path,
    embedder,
    collection,
    language: str | None = None,
) -> dict:
    """Run the full ingestion pipeline for one audio file."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Convert to 16k mono WAV (skip if already wav in correct form? we keep simple)
    wav_path = input_path
    if input_path.suffix.lower() != ".wav":
        wav_path = input_path.with_suffix(".wav")
        if not wav_path.exists():
            convert_to_wav(input_path, wav_path)

    # 2) Transcribe (or reuse existing transcript)
    transcript_path = TRANSCRIPTS_DIR / f"{wav_path.stem}.json"
    if transcript_path.exists():
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    else:
        transcript = transcribe_file(wav_path, language=language)
        transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) Chunk
    recording_id = wav_path.stem
    recorded_ts = int(wav_path.stat().st_mtime)
    chunks = make_chunks(transcript, recording_id=recording_id, recorded_ts=recorded_ts)
    chunks_path = CHUNKS_DIR / f"{wav_path.stem}.chunks.json"
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4) Index into Chroma
    index_chunks(chunks, embedder, collection)

    return {
        "recording_id": recording_id,
        "wav_path": str(wav_path),
        "transcript_path": str(transcript_path),
        "chunks_path": str(chunks_path),
        "num_segments": len(transcript.get("segments", [])),
        "num_chunks": len(chunks),
    }
