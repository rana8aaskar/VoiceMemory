"""Simple in-memory background jobs for long uploads (demo/local use)."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    id: str
    user_id: str
    kind: str
    status: str = "queued"  # queued|running|done|failed
    stage: str = "queued"
    detail: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


_JOBS: dict[str, Job] = {}
_LOCK = threading.Lock()


def create_job(user_id: str, kind: str) -> Job:
    job = Job(id=str(uuid.uuid4()), user_id=user_id, kind=kind)
    with _LOCK:
        _JOBS[job.id] = job
    return job


def get_job(job_id: str) -> Job | None:
    with _LOCK:
        return _JOBS.get(job_id)


def update_job(job_id: str, **kwargs: Any) -> Job | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return None
        for k, v in kwargs.items():
            setattr(job, k, v)
        job.updated_at = time.time()
        return job


def job_to_dict(job: Job) -> dict[str, Any]:
    return {
        "id": job.id,
        "kind": job.kind,
        "status": job.status,
        "stage": job.stage,
        "detail": job.detail,
        "result": job.result,
        "error": job.error,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


def run_job_thread(job_id: str, fn: Callable[[], dict[str, Any]]) -> None:
    def _runner() -> None:
        update_job(job_id, status="running", stage="starting", detail="Starting...")
        try:
            result = fn()
            update_job(job_id, status="done", stage="done", detail="Completed", result=result)
        except Exception as e:
            update_job(job_id, status="failed", stage="failed", detail="Failed", error=str(e))

    t = threading.Thread(target=_runner, daemon=True, name=f"job-{job_id}")
    t.start()
