"""Transcribe WAV audio files with faster-whisper and save timestamped segments.

Why this exists:
- The project needs text + timestamps from audio (citations depend on timestamps).
- We save transcripts to JSON so we don't transcribe the same file again.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from faster_whisper import WhisperModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"

# "small" is a good balance for CPU. "int8" makes it lighter/faster on CPU.
MODEL_SIZE = "small"
COMPUTE_TYPE = "int8"


def transcribe_file(model: WhisperModel, audio_path: Path) -> dict:
    """Transcribe one audio file and return a JSON-serializable dict."""
    start_time = time.time()

    # vad_filter=True skips silent parts, which usually improves results/speed.
    segments_iter, info = model.transcribe(str(audio_path), vad_filter=True)

    segments = []
    for seg in segments_iter:
        segments.append(
            {
                "start": round(seg.start, 2),  # seconds
                "end": round(seg.end, 2),      # seconds
                "text": seg.text.strip(),
            }
        )

    elapsed = round(time.time() - start_time, 2)

    return {
        "file": audio_path.name,
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration_seconds": round(info.duration, 2),
        "transcription_time_seconds": elapsed,
        "segments": segments,
    }


def main() -> None:
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(RAW_DIR.glob("*.wav"))
    if not wav_files:
        print(f"No WAV files found in {RAW_DIR}")
        return

    print(f"Loading Whisper model: {MODEL_SIZE} ({COMPUTE_TYPE}) on CPU")
    # device="cpu" forces CPU mode (avoids CUDA/GPU library errors on machines without CUDA setup)
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type=COMPUTE_TYPE)

    for audio_path in wav_files:
        out_path = TRANSCRIPTS_DIR / f"{audio_path.stem}.json"

        # Cache: don't re-transcribe if transcript already exists.
        if out_path.exists():
            print(f"Skipping (transcript exists): {out_path.name}")
            continue

        print(f"\nTranscribing: {audio_path.name}")
        result = transcribe_file(model, audio_path)

        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved: {out_path}")
        print(f"  language={result['language']} duration={result['duration_seconds']}s segments={len(result['segments'])} time={result['transcription_time_seconds']}s")


if __name__ == "__main__":
    main()
