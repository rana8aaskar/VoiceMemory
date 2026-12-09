"""Transcribe audio files with Groq Whisper and save timestamped segments.

Why this exists:
- The project needs text + timestamps from audio (citations depend on timestamps).
- We save transcripts to JSON so we don't transcribe the same file again.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"

GROQ_WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
# Optional hint: "hi", "en", etc. Leave empty for auto-detect.
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE") or None


def get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
    return Groq(api_key=api_key)


def _segments_from_response(resp) -> list[dict]:
    """Extract segments from Groq transcription response (verbose_json)."""
    raw_segments = getattr(resp, "segments", None) or []
    segments = []
    for seg in raw_segments:
        # seg may be an object or dict depending on SDK response
        start = seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", None)
        end = seg.get("end") if isinstance(seg, dict) else getattr(seg, "end", None)
        text = seg.get("text") if isinstance(seg, dict) else getattr(seg, "text", "")
        if start is None or end is None:
            continue
        segments.append(
            {
                "start": round(float(start), 2),
                "end": round(float(end), 2),
                "text": (text or "").strip(),
            }
        )

    # Fallback: if no segments were returned, store whole transcript as one segment.
    if not segments:
        text = getattr(resp, "text", None) or (resp.get("text") if isinstance(resp, dict) else "")
        if text:
            segments = [{"start": 0.0, "end": 0.0, "text": str(text).strip()}]
    return segments


def transcribe_file(
    audio_path: Path,
    model: str = GROQ_WHISPER_MODEL,
    language: str | None = None,
) -> dict:
    """Transcribe one audio file via Groq Whisper and return a JSON-serializable dict."""
    client = get_client()
    start_time = time.time()
    selected_language = language or WHISPER_LANGUAGE

    with open(audio_path, "rb") as f:
        kwargs = {
            "file": (audio_path.name, f.read()),
            "model": model,
            "response_format": "verbose_json",
            "temperature": 0,
        }
        if selected_language:
            kwargs["language"] = selected_language

        resp = client.audio.transcriptions.create(**kwargs)

    elapsed = round(time.time() - start_time, 2)
    segments = _segments_from_response(resp)

    # verbose_json may include language/duration; handle object/dict safely
    language = getattr(resp, "language", None)
    if language is None and isinstance(resp, dict):
        language = resp.get("language")
    duration = getattr(resp, "duration", None)
    if duration is None and isinstance(resp, dict):
        duration = resp.get("duration")

    return {
        "file": audio_path.name,
        "language": language,
        "duration_seconds": round(float(duration), 2) if duration is not None else None,
        "transcription_time_seconds": elapsed,
        "model": model,
        "segments": segments,
    }


def main() -> None:
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(RAW_DIR.glob("*.wav"))
    if not wav_files:
        print(f"No WAV files found in {RAW_DIR}")
        return

    print(f"Using Groq Whisper model: {GROQ_WHISPER_MODEL}")

    for audio_path in wav_files:
        out_path = TRANSCRIPTS_DIR / f"{audio_path.stem}.json"

        # Cache: don't re-transcribe if transcript already exists.
        if out_path.exists():
            print(f"Skipping (transcript exists): {out_path.name}")
            continue

        print(f"\nTranscribing: {audio_path.name}")
        result = transcribe_file(audio_path)

        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved: {out_path}")
        print(
            f"  language={result['language']} duration={result['duration_seconds']}s "
            f"segments={len(result['segments'])} time={result['transcription_time_seconds']}s"
        )


if __name__ == "__main__":
    main()
