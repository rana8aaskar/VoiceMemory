"""Chunk transcript segments into ~30-60 second pieces for retrieval.

Why chunking matters:
- A whole recording embedding is too vague.
- Tiny chunks lose context.
- ~30-60s chunks are a practical middle ground (guide recommends ~45s).
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

TARGET_SECONDS = 45      # aim for ~45s chunks
MAX_SECONDS = 60         # don't let a chunk grow much beyond this
OVERLAP_SEGMENTS = 1     # keep last 1 segment in the next chunk for context overlap


def load_transcript(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_chunks(transcript: dict, recording_id: str, recorded_ts: int) -> list[dict]:
    """Merge consecutive Whisper segments into time-based chunks."""
    segments = transcript.get("segments", [])
    chunks: list[dict] = []

    current: list[dict] = []
    chunk_start = None
    chunk_end = None
    # Track how many segments at the start of `current` are overlap from previous chunk.
    overlap_count = 0

    def flush_chunk(final: bool = False) -> None:
        nonlocal current, chunk_start, chunk_end, overlap_count
        if not current:
            return

        # Build speaker-aware text (prefix when speaker changes).
        parts = []
        last_speaker = None
        speakers_seen = []
        for s in current:
            t = (s.get("text") or "").strip()
            if not t:
                continue
            speaker = s.get("speaker")
            if speaker and speaker != "Unknown":
                if speaker not in speakers_seen:
                    speakers_seen.append(speaker)
                if speaker != last_speaker:
                    parts.append(f"{speaker}: {t}")
                    last_speaker = speaker
                    continue
            parts.append(t)
        text = " ".join(parts).strip()
        if not text:
            current = []
            chunk_start = None
            chunk_end = None
            overlap_count = 0
            return

        chunk_index = len(chunks)
        chunk = {
            "id": f"{recording_id}_chunk_{chunk_index:03d}",
            "recording_id": recording_id,
            "chunk_index": chunk_index,
            "start": round(float(chunk_start), 2),
            "end": round(float(chunk_end), 2),
            "text": text,
            "recorded_ts": int(recorded_ts),  # integer timestamp (useful for date filtering later)
            "title": recording_id,
        }
        if speakers_seen:
            chunk["speakers"] = ", ".join(speakers_seen)
        chunks.append(chunk)

        if final:
            current = []
            chunk_start = None
            chunk_end = None
            overlap_count = 0
            return

        # Overlap: keep the last N segments as the start of the next chunk.
        if OVERLAP_SEGMENTS > 0:
            current = current[-OVERLAP_SEGMENTS:]
            chunk_start = current[0]["start"]
            chunk_end = current[-1]["end"]
            overlap_count = len(current)
        else:
            current = []
            chunk_start = None
            chunk_end = None
            overlap_count = 0

    for seg in segments:
        if chunk_start is None:
            chunk_start = seg["start"]
        current.append(seg)
        chunk_end = seg["end"]

        duration = float(chunk_end) - float(chunk_start)
        if duration >= TARGET_SECONDS:
            flush_chunk(final=False)

    # Flush leftovers only if there's new content beyond the overlap.
    if current and len(current) > overlap_count:
        flush_chunk(final=True)

    return chunks


def process_transcript_file(path: Path) -> list[dict]:
    transcript = load_transcript(path)
    recording_id = path.stem  # e.g. "WhatsApp Audio 2026-12-08 at 19.33.23"
    recorded_ts = int(path.stat().st_mtime)  # simple default; replace with real recording date later
    return make_chunks(transcript, recording_id=recording_id, recorded_ts=recorded_ts)


def main() -> None:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    transcript_files = sorted(TRANSCRIPTS_DIR.glob("*.json"))

    if not transcript_files:
        print(f"No transcript JSON files found in {TRANSCRIPTS_DIR}")
        return

    for path in transcript_files:
        chunks = process_transcript_file(path)
        out_path = CHUNKS_DIR / f"{path.stem}.chunks.json"
        out_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"\n{path.name}")
        print(f"  chunks: {len(chunks)}")
        for c in chunks[:3]:
            print(f"  - {c['id']} [{c['start']}s -> {c['end']}s] {c['text'][:80]}...")


if __name__ == "__main__":
    main()
