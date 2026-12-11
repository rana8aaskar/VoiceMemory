"""Speaker diarization (who spoke when) using pyannote.audio.

What this does:
- Takes an audio file
- Detects speaker turns (time ranges)
- Assigns labels like SPEAKER_00, SPEAKER_01
- We then map those to friendly names (Speaker 1, Speaker 2)

Note:
- Requires pyannote.audio + torch installed.
- Requires HF_TOKEN in .env and access accepted for the pyannote model on Hugging Face.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

DIARIZATION_MODEL = os.getenv("PYANNOTE_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")


def _load_audio_waveform(audio_path: Path):
    """Load audio as torch waveform dict without relying on torchcodec."""
    import torch

    # Prefer soundfile (avoids torchcodec/ffmpeg DLL issues on Windows).
    try:
        import soundfile as sf
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        # soundfile shape: (samples, channels) -> torch expects (channels, samples)
        waveform = torch.from_numpy(data.T)
        return {"waveform": waveform, "sample_rate": sr}
    except Exception:
        pass

    # Fallback: torchaudio (may use torchcodec depending on install)
    import torchaudio
    waveform, sr = torchaudio.load(str(audio_path))
    return {"waveform": waveform, "sample_rate": sr}


def diarize_audio(audio_path: Path) -> list[dict]:
    """Return speaker segments: [{start, end, speaker}, ...]."""
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN is missing in .env (needed for pyannote diarization).")

    try:
        from pyannote.audio import Pipeline
    except Exception as e:
        raise RuntimeError(
            "pyannote.audio is not installed. Install it before using diarization."
        ) from e

    # pyannote versions differ: some use use_auth_token=, newer use token=
    try:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=hf_token)

    # Pass preloaded waveform to avoid torchcodec decoding issues on Windows.
    audio_input = _load_audio_waveform(audio_path)
    output = pipeline(audio_input)

    # pyannote 3.x returns an Annotation; newer versions may return DiarizeOutput.
    diarization = output
    if not hasattr(diarization, "itertracks"):
        # Try common attributes on newer pyannote outputs
        for attr in ("speaker_diarization", "exclusive_speaker_diarization", "annotation"):
            if hasattr(output, attr):
                diarization = getattr(output, attr)
                break

    segments: list[dict] = []
    # diarization.itertracks(yield_label=True) yields (segment, track, speaker_label)
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append(
            {
                "start": round(float(turn.start), 2),
                "end": round(float(turn.end), 2),
                "speaker": str(speaker),
            }
        )
    return segments


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers_to_segments(transcript_segments: list[dict], diarization_segments: list[dict]) -> list[dict]:
    """Attach a speaker label to each transcript segment by max time overlap."""
    if not diarization_segments:
        return transcript_segments

    # Map raw labels (SPEAKER_00) to friendly names in order of appearance.
    name_map: dict[str, str] = {}
    next_num = 1

    def friendly(label: str) -> str:
        nonlocal next_num
        if label not in name_map:
            name_map[label] = f"Speaker {next_num}"
            next_num += 1
        return name_map[label]

    labeled = []
    for seg in transcript_segments:
        s_start = float(seg.get("start", 0.0))
        s_end = float(seg.get("end", 0.0))
        best_speaker = None
        best_overlap = 0.0

        for d in diarization_segments:
            ov = _overlap(s_start, s_end, float(d["start"]), float(d["end"]))
            if ov > best_overlap:
                best_overlap = ov
                best_speaker = d["speaker"]

        out = dict(seg)
        if best_speaker:
            out["speaker"] = friendly(best_speaker)
            out["speaker_raw"] = best_speaker
        else:
            out["speaker"] = "Unknown"
        labeled.append(out)

    return labeled
