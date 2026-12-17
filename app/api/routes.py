from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.answer.llm import generate_answer
from app.answer.prompt import build_messages, format_timestamp
from app.auth.db import upsert_google_user
from app.auth.deps import get_current_user
from app.auth.google import verify_google_id_token
from app.auth.security import create_access_token
from app.delete_recording import delete_files_for_recording, delete_vectors
from app.ingest.pipeline import ingest_audio_file
from app.retrieve.hybrid import hybrid_search
from app.retrieve.rerank import rerank_chunks
from app.api.security import rate_limit, sanitize_filename
from app.api.jobs import create_job, get_job, job_to_dict, run_job_thread, update_job
from app.storage import delete_recording_files, ensure_local, list_files, save_upload
from app.db import backend_name, fetchone, get_conn
import os
import re


ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac"}
MAX_UPLOAD_MB = 50

router = APIRouter()


class GoogleAuthRequest(BaseModel):
    credential: str = Field(..., description="Google ID token credential")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="User question")
    top_k: int = Field(5, ge=1, le=10, description="How many chunks to retrieve")
    date_from: str | None = Field(None, description="Optional start date filter (YYYY-MM-DD)")
    date_to: str | None = Field(None, description="Optional end date filter (YYYY-MM-DD)")
    use_rerank: bool = Field(True, description="Rerank retrieved chunks with cross-encoder")


class Citation(BaseModel):
    source: int
    recording_id: str
    start: float
    end: float
    start_label: str
    end_label: str
    chunk_id: str
    speakers: str | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/health/db")
def health_db():
    """Lightweight DB ping used by scheduled keep-alive checks."""
    with get_conn() as conn:
        row = fetchone(conn, "SELECT 1 AS ok")
    return {"status": "ok", "db": backend_name(), "result": row["ok"] if row else None}


@router.post("/auth/google")
def auth_google(payload: GoogleAuthRequest, request: Request):
    rate_limit(request, "auth_google", limit=20, window_seconds=60)
    try:
        profile = verify_google_id_token(payload.credential)
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Google authentication failed: {e}")

    user = upsert_google_user(profile)
    token = create_access_token(user)
    return {"access_token": token, "token_type": "bearer", "user": user}


@router.get("/auth/me")
def auth_me(current_user: dict = Depends(get_current_user)):
    return {"user": current_user}


@router.get("/audio/{recording_id}")
def get_audio(
    recording_id: str,
    start: float | None = None,
    end: float | None = None,
    background_tasks: BackgroundTasks = None,
    current_user: dict = Depends(get_current_user),
):
    """Serve audio for a user's recording. Optional start/end returns a clipped segment."""
    source = _get_audio_file_for_user(current_user["id"], recording_id)
    return _serve_audio_clip(source, recording_id, start, end, background_tasks)


@router.get("/demo/audio/{recording_id}")
def get_demo_audio(
    recording_id: str,
    request: Request,
    start: float | None = None,
    end: float | None = None,
    background_tasks: BackgroundTasks = None,
):
    """Public read-only demo audio for configured demo user."""
    rate_limit(request, "demo_audio", limit=60, window_seconds=60)
    demo_user_id = _get_demo_user_id()
    source = _get_audio_file_for_user(demo_user_id, recording_id)
    return _serve_audio_clip(source, recording_id, start, end, background_tasks)


def _list_recordings_for_user(request: Request, user_id: str):
    collection = request.app.state.collection
    data = collection.get(include=["metadatas"], where={"user_id": user_id})

    seen = {}
    for meta in data.get("metadatas", []):
        rec_id = meta.get("recording_id", "unknown")
        if rec_id not in seen:
            seen[rec_id] = {
                "recording_id": rec_id,
                "title": meta.get("title", rec_id),
                "recorded_ts": meta.get("recorded_ts"),
                "recorded_at": meta.get("recorded_at"),
            }

    recordings = list(seen.values())
    recordings.sort(key=lambda r: (r.get("recorded_at") or "", r.get("recorded_ts") or 0), reverse=True)
    return {"recordings": recordings}


def _get_audio_file_for_user(user_id: str, recording_id: str) -> Path:
    names = [
        name
        for name in list_files(user_id, "raw")
        if name.startswith(f"{recording_id}.")
        and not name.endswith((".diarize.wav", ".transcribe.mp3"))
    ]
    if not names:
        raise HTTPException(status_code=404, detail="Audio not found")

    # Prefer wav, then alphabetical, for a deterministic pick.
    names.sort(key=lambda n: (n.lower().endswith(".wav"), n))
    for name in names:
        path = ensure_local(user_id, "raw", name)
        if path and path.is_file():
            return path
    raise HTTPException(status_code=404, detail="Audio not found")


def _serve_audio_clip(source: Path, recording_id: str, start: float | None, end: float | None, background_tasks: BackgroundTasks | None):
    if start is None and end is None:
        return FileResponse(source)

    safe_start = max(0.0, float(start or 0.0))
    safe_end = float(end) if end is not None else None
    if safe_end is not None and safe_end <= safe_start:
        raise HTTPException(status_code=400, detail="Invalid audio range")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp_path = Path(tmp.name)

    cmd = ["ffmpeg", "-y", "-i", str(source), "-ss", str(safe_start)]
    if safe_end is not None:
        cmd += ["-to", str(safe_end)]
    cmd += ["-ac", "1", "-ar", "16000", "-b:a", "96k", str(tmp_path)]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not tmp_path.exists():
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="Failed to create audio clip")

    if background_tasks is not None:
        background_tasks.add_task(tmp_path.unlink, missing_ok=True)
    return FileResponse(tmp_path, media_type="audio/mpeg", filename=f"{recording_id}_{int(safe_start)}_{int(safe_end or 0)}.mp3")


@router.get("/demo/recordings")
def demo_list_recordings(request: Request):
    """Public read-only demo: list recordings for the configured demo user."""
    rate_limit(request, "demo_recordings", limit=60, window_seconds=60)
    demo_user_id = _get_demo_user_id()
    return _list_recordings_for_user(request, demo_user_id)


@router.get("/recordings")
def list_recordings(request: Request, current_user: dict = Depends(get_current_user)):
    return _list_recordings_for_user(request, current_user["id"])


@router.delete("/recordings/{recording_id}")
def delete_recording(recording_id: str, current_user: dict = Depends(get_current_user)):
    deleted_files = delete_recording_files(current_user["id"], recording_id)
    deleted_vectors = delete_vectors(recording_id, current_user["id"])
    return {
        "status": "ok",
        "recording_id": recording_id,
        "deleted_files": deleted_files,
        "deleted_vectors": deleted_vectors,
    }


@router.post("/upload")
async def upload_audio(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(None),
    recorded_at: str | None = Form(None),
    enable_diarization: bool = Form(False),
    current_user: dict = Depends(get_current_user),
):
    rate_limit(request, f"upload:{current_user['id']}", limit=10, window_seconds=300)
    file.filename = sanitize_filename(file.filename or "")
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise HTTPException(status_code=400, detail=f"File too large ({size_mb:.1f} MB). Max is {MAX_UPLOAD_MB} MB.")

    # Save to local cache (and mirror to Supabase Storage when configured).
    save_path = save_upload(current_user["id"], file.filename, contents)

    app = request.app
    user_id = current_user["id"]
    job = create_job(user_id=user_id, kind="upload_ingest")
    update_job(job.id, stage="queued", detail="Queued for processing")

    def _work():
        def progress(stage, detail):
            update_job(job.id, stage=stage, detail=detail)
        return ingest_audio_file(
            input_path=save_path,
            embedder=app.state.embedder,
            collection=app.state.collection,
            user_id=user_id,
            language=language,
            enable_diarization=enable_diarization,
            recorded_at=recorded_at,
            progress_cb=progress,
        )

    run_job_thread(job.id, _work)
    return {"status": "queued", "job_id": job.id, "filename": file.filename}


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str, current_user: dict = Depends(get_current_user)):
    job = get_job(job_id)
    if not job or job.user_id != current_user["id"]:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_to_dict(job)


def _extract_citation_refs(answer: str) -> list[int]:
    # Matches [1], [2] etc.
    refs = []
    for m in re.finditer(r"\[(\d+)\]", answer or ""):
        n = int(m.group(1))
        if n not in refs:
            refs.append(n)
    return refs


def _get_demo_user_id() -> str:
    demo_user_id = (os.getenv("DEMO_USER_ID") or "").strip()
    if not demo_user_id:
        raise HTTPException(status_code=404, detail="Demo is not configured")
    return demo_user_id


def _ask_for_user(payload: AskRequest, request: Request, user_id: str) -> AskResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="Question is too long.")

    app = request.app
    embedder = app.state.embedder
    collection = app.state.collection
    reranker = getattr(app.state, "reranker", None)

    # Retrieve more candidates first, then rerank down to top_k.
    candidate_k = max(payload.top_k * 4, 20)
    chunks = hybrid_search(
        question=question,
        embedder=embedder,
        collection=collection,
        top_k=candidate_k,
        candidate_k=candidate_k,
        use_vector=True,
        use_bm25=True,
        date_from=payload.date_from,
        date_to=payload.date_to,
        user_id=user_id,
    )

    if not chunks:
        if payload.date_from or payload.date_to:
            msg = "I could not find that in your recordings for the selected time range."
        else:
            msg = "I could not find that in your recordings."
        return AskResponse(question=question, answer=msg, citations=[])

    if payload.use_rerank:
        chunks = rerank_chunks(question, chunks, top_k=payload.top_k, reranker=reranker)
    else:
        chunks = chunks[: payload.top_k]

    messages = build_messages(question, chunks)
    answer = generate_answer(messages)

    citations = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        citations.append(
            Citation(
                source=i,
                recording_id=meta.get("recording_id", "unknown"),
                start=float(meta.get("start", 0.0)),
                end=float(meta.get("end", 0.0)),
                start_label=format_timestamp(float(meta.get("start", 0.0))),
                end_label=format_timestamp(float(meta.get("end", 0.0))),
                chunk_id=chunk["id"],
                speakers=meta.get("speakers"),
            )
        )

    # Show only citations actually referenced in the answer (fallback to top 2).
    refs = _extract_citation_refs(answer)
    not_found = "could not find that in your recordings" in (answer or "").lower()
    if refs:
        selected = [c for c in citations if c.source in refs]
        if selected:
            citations = selected
    elif not_found:
        citations = []
    else:
        citations = citations[:2]

    # Clean citation markers from the displayed answer.
    clean_answer = re.sub(r"\s*\[\d+\]", "", answer).strip()
    clean_answer = re.sub(r"\s{2,}", " ", clean_answer)

    return AskResponse(question=question, answer=clean_answer, citations=citations)


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request, current_user: dict = Depends(get_current_user)):
    rate_limit(request, f"ask:{current_user['id']}", limit=30, window_seconds=60)
    return _ask_for_user(payload, request, current_user["id"])


@router.post("/demo/ask", response_model=AskResponse)
def demo_ask(payload: AskRequest, request: Request):
    """Public read-only demo Q&A for configured demo user."""
    rate_limit(request, "demo_ask", limit=20, window_seconds=60)
    demo_user_id = _get_demo_user_id()
    return _ask_for_user(payload, request, demo_user_id)
