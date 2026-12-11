"""Convert raw audio files to 16 kHz mono WAV for transcription.

Why this exists:
- Speech models (like Whisper) work best with consistent audio input.
- 16 kHz mono WAV is a simple, reliable format for transcription.
- We keep this as a script so the same conversion can be reused later.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


# Project root = voicememory/ (two levels up from app/ingest/convert.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Audio extensions we want to convert. (We skip .wav outputs.)
INPUT_EXTENSIONS = {".mp4", ".m4a", ".mp3", ".ogg", ".flac", ".wav_input"}


def convert_to_wav(input_path: Path, output_path: Path) -> None:
    """Convert one audio file to 16 kHz mono WAV using ffmpeg."""
    command = [
        "ffmpeg",
        "-y",  # overwrite output if it already exists (safe because we control the output name)
        "-i",
        str(input_path),
        "-ar",
        "16000",  # sample rate: 16,000 samples/second
        "-ac",
        "1",  # audio channels: 1 = mono
        "-c:a",
        "pcm_s16le",  # WAV audio codec (uncompressed PCM)
        str(output_path),
    ]

    print(f"Converting: {input_path.name} -> {output_path.name}")
    result = subprocess.run(command, capture_output=True, text=True)

    # ffmpeg returns exit code 0 on success. Non-zero means something failed.
    if result.returncode != 0:
        print("FFmpeg failed!")
        print(result.stderr)  # ffmpeg writes details/progress/errors to stderr
        raise RuntimeError(f"ffmpeg failed for {input_path.name}")


def convert_for_transcription(input_path: Path, output_path: Path) -> None:
    """Create a small compressed audio file for Whisper upload (mp3)."""
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "64k",
        str(output_path),
    ]
    print(f"Creating transcription copy: {input_path.name} -> {output_path.name}")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print("FFmpeg failed!")
        print(result.stderr)
        raise RuntimeError(f"ffmpeg failed for {input_path.name}")


def main() -> None:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw audio folder not found: {RAW_DIR}")

    audio_files = [
        p
        for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".m4a", ".mp3", ".ogg", ".flac"}
    ]

    if not audio_files:
        print(f"No audio files found in {RAW_DIR}")
        return

    for input_path in audio_files:
        output_path = input_path.with_suffix(".wav")

        # Simple guard: avoid re-converting if WAV already exists.
        if output_path.exists():
            print(f"Skipping (already exists): {output_path.name}")
            continue

        convert_to_wav(input_path, output_path)

    print("Done.")


if __name__ == "__main__":
    main()
