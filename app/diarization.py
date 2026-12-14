"""Shared diarization switch helpers.

Kept dependency-free so unit tests and callers can import it without loading
the ingestion pipeline (which pulls in groq/torch etc.).
"""

from __future__ import annotations

import os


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
