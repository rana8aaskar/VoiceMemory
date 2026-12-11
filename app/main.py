from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer

from app.api.routes import router
from app.retrieve.rerank import get_reranker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "segments"


@asynccontextmanager
async def lifespan(app: FastAPI):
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


app = FastAPI(title="VoiceMemory API", version="0.1.0", lifespan=lifespan)

# Allow local React dev server to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
