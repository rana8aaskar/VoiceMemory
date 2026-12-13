from __future__ import annotations

import os
from contextlib import asynccontextmanager

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer

from app.api.routes import router
from app.config import CHROMA_DIR, COLLECTION_NAME, DATA_DIR, EMBEDDING_MODEL_NAME, ensure_data_dirs
from app.retrieve.rerank import get_reranker


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_data_dirs()
    print(f"Using DATA_DIR: {DATA_DIR}")

    # Load heavy resources once at startup (not per request).
    print("Loading embedding model...")
    app.state.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("Opening ChromaDB...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    app.state.collection = client.get_or_create_collection(name=COLLECTION_NAME)

    print("Loading reranker model...")
    app.state.reranker = get_reranker()

    yield
    # No special cleanup needed for now.


load_dotenv()

app = FastAPI(title="VoiceMemory API", version="0.1.0", lifespan=lifespan)

# Allow local/dev/prod frontends (configure via CORS_ORIGINS env, comma-separated).
cors_origins_env = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
allow_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


app.include_router(router)
