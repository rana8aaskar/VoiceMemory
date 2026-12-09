from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.answer.llm import generate_answer
from app.answer.prompt import build_messages, format_timestamp
from app.ingest.pipeline import ingest_audio_file
from app.delete_recording import delete_files_for_recording, delete_from_chroma
from app.retrieve.hybrid import hybrid_search


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac"}
MAX_UPLOAD_MB = 50


router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    top_k: int = Field(5, ge=1, le=10, description="How many chunks to retrieve")


class Citation(BaseModel):
    source: int
    recording_id: str
    start: float
    end: float
    start_label: str
    end_label: str
    chunk_id: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/recordings")
def list_recordings(request: Request):
    collection = request.app.state.collection
    data = collection.get(include=["metadatas"])

    seen = {}
    for meta in data.get("metadatas", []):
        rec_id = meta.get("recording_id", "unknown")
        if rec_id not in seen:
            seen[rec_id] = {
                "recording_id": rec_id,
                "title": meta.get("title", rec_id),
                "recorded_ts": meta.get("recorded_ts"),
            }

    return {"recordings": list(seen.values())}


@router.delete("/recordings/{recording_id}")
def delete_recording(recording_id: str):
    deleted_files = delete_files_for_recording(recording_id)
    deleted_vectors = delete_from_chroma(recording_id)
    return {
        "status": "ok",
        "recording_id": recording_id,
        "deleted_files": [str(p) for p in deleted_files],
        "deleted_vectors": deleted_vectors,
    }


@router.post("/upload")
async def upload_audio(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = None,
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    save_path = RAW_DIR / file.filename

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise HTTPException(status_code=400, detail=f"File too large ({size_mb:.1f} MB). Max is {MAX_UPLOAD_MB} MB.")

    save_path.write_bytes(contents)

    try:
        result = ingest_audio_file(
            input_path=save_path,
            embedder=request.app.state.embedder,
            collection=request.app.state.collection,
            language=language,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return {"status": "ok", **result}


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    app = request.app
    embedder = app.state.embedder
    collection = app.state.collection

    chunks = hybrid_search(
        question=question,
        embedder=embedder,
        collection=collection,
        top_k=payload.top_k,
        candidate_k=20,
        use_vector=True,
        use_bm25=True,
    )

    if not chunks:
        return AskResponse(question=question, answer="I could not find that in your recordings.", citations=[])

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
            )
        )

    return AskResponse(question=question, answer=answer, citations=citations)
