"""Simple ingestion pipeline: save audio -> convert -> transcribe -> chunk -> index."""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.config import user_dirs as _user_dirs
from app.index.store import index_chunks
from app.ingest.chunk import make_chunks
from app.ingest.convert import convert_for_transcription
from app.ingest.diarize import assign_speakers_to_segments, diarize_audio
from app.ingest.transcribe import transcribe_file
from app.storage import ensure_local, upload_file


def get_user_dirs(user_id: str) -> dict[str, Path]:
    return _user_dirs(user_id)


def is_diarization_enabled(enable_diarization: bool | None = None) -> bool:
    """Return whether diarization should run.

    ENABLE_DIARIZATION acts as the master switch for hosted deploys:
    - env false => always off
    - env true  => caller/UI flag may enable it
    - when caller passes None, env alone decides
    """
    env_enabled = os.getenv("ENABLE_DIARIZATION", "false").lower() == "true"
    requested = env_enabled if enable_diarization is None else bool(enable_diarization)
    return env_enabled and requested


def ingest_audio_file(
    input_path: Path,
    embedder,
    collection,
    user_id: str,
    language: str | None = None,
    enable_diarization: bool | None = None,
    recorded_at: str | None = None,
    progress_cb=None,
) -> dict:
    """Run the full ingestion pipeline for one audio file (user-scoped)."""
    def report(stage: str, detail: str = ""):
        if progress_cb:
            try:
                progress_cb(stage, detail)
            except Exception:
                pass
    dirs = get_user_dirs(user_id)
    for key in ("raw", "transcripts", "chunks"):
        dirs[key].mkdir(parents=True, exist_ok=True)

    recording_id = input_path.stem

    report("preparing", "Preparing audio...")
    # 1) Create a small compressed copy for Groq transcription (avoids 25MB upload limit).
    transcribe_path = input_path
    temp_transcribe_path = None
    suffix = input_path.suffix.lower()
    if suffix == ".wav" or input_path.stat().st_size > 20 * 1024 * 1024:
        temp_transcribe_path = dirs["raw"] / f"{recording_id}.transcribe.mp3"
        convert_for_transcription(input_path, temp_transcribe_path)
        transcribe_path = temp_transcribe_path

    # 2) Transcribe (or reuse existing transcript)
    report("transcribing", "Transcribing audio (this can take a while for long files)...")
    transcript_path = dirs["transcripts"] / f"{recording_id}.json"
    # Pull a cached transcript from object storage if it is not on this machine.
    ensure_local(user_id, "transcripts", transcript_path.name)
    if transcript_path.exists():
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    else:
        try:
            transcript = transcribe_file(transcribe_path, language=language)
        finally:
            if temp_transcribe_path and temp_transcribe_path.exists():
                temp_transcribe_path.unlink()

        # 2b) Optional speaker diarization (adds speaker labels to segments)
        diarization_enabled = is_diarization_enabled(enable_diarization)
        if diarization_enabled:
            diarize_input = input_path
            temp_diarize_path = None
            try:
                # soundfile/pyannote may not decode mp4/m4a directly on Windows; use wav.
                if input_path.suffix.lower() not in {".wav", ".flac", ".ogg"}:
                    temp_diarize_path = dirs["raw"] / f"{recording_id}.diarize.wav"
                    convert_for_transcription(input_path, temp_diarize_path)
                    diarize_input = temp_diarize_path

                report("diarizing", "Detecting speakers (can be slow on long audio)...")
                print("Running speaker diarization...")
                diarization_segments = diarize_audio(diarize_input)
                transcript["segments"] = assign_speakers_to_segments(
                    transcript.get("segments", []),
                    diarization_segments,
                )
                transcript["diarization"] = {
                    "enabled": True,
                    "model": os.getenv("PYANNOTE_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1"),
                    "num_speakers": len({s.get('speaker') for s in transcript['segments'] if s.get('speaker')}),
                }
                print(f"Diarization done. speakers={transcript['diarization']['num_speakers']}")
            except Exception as e:
                # Don't fail the whole upload if diarization fails.
                transcript["diarization"] = {"enabled": True, "error": str(e)}
                print(f"Diarization skipped/failed: {e}")
            finally:
                if temp_diarize_path and temp_diarize_path.exists():
                    temp_diarize_path.unlink()

        transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
        upload_file(user_id, "transcripts", transcript_path.name)

    # Cleanup temp file if transcript already existed
    if temp_transcribe_path and temp_transcribe_path.exists():
        temp_transcribe_path.unlink()

    # 3) Chunk
    report("chunking", "Creating chunks...")
    recorded_ts = int(input_path.stat().st_mtime)
    recorded_at_value = (recorded_at or "").strip() or None
    chunks = make_chunks(transcript, recording_id=recording_id, recorded_ts=recorded_ts)
    for chunk in chunks:
        if recorded_at_value:
            chunk["recorded_at"] = recorded_at_value
        chunk.setdefault("metadata", {})["user_id"] = user_id
        if recorded_at_value:
            chunk.setdefault("metadata", {})["recorded_at"] = recorded_at_value
    chunks_path = dirs["chunks"] / f"{recording_id}.chunks.json"
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    upload_file(user_id, "chunks", chunks_path.name)

    # 4) Index into Chroma
    report("indexing", "Indexing chunks for search...")
    index_chunks(chunks, embedder, collection)

    return {
        "recording_id": recording_id,
        "source_path": str(input_path),
        "transcript_path": str(transcript_path),
        "chunks_path": str(chunks_path),
        "num_segments": len(transcript.get("segments", [])),
        "num_chunks": len(chunks),
    }
