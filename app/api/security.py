"""Simple API security guardrails (demo-friendly)."""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


# Simple in-memory rate limiter (per process).
# Good enough for local/demo; use Redis for production multi-worker setups.
_REQUESTS: dict[str, deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    # If behind a trusted proxy, X-Forwarded-For can be used.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit(request: Request, key: str, limit: int, window_seconds: int) -> None:
    now = time.time()
    bucket_key = f"{key}:{_client_ip(request)}"
    q = _REQUESTS[bucket_key]

    # Drop old timestamps
    while q and (now - q[0]) > window_seconds:
        q.popleft()

    if len(q) >= limit:
        raise HTTPException(status_code=429, detail="Too many requests. Please try again later.")

    q.append(now)


def sanitize_filename(name: str) -> str:
    # Keep only the base name to prevent path traversal.
    base = os.path.basename(name or "").strip()
    return base.replace("\x00", "")
