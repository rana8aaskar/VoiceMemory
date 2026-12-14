from __future__ import annotations

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import DATA_DIR, ensure_data_dirs
from app.embed import get_embedder
from app.index.store import get_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_data_dirs()
    print(f"Using DATA_DIR: {DATA_DIR}")

    # Load resources at startup. Embeddings can be remote (HF) to keep memory low.
    print("Loading embedding backend...")
    app.state.embedder = get_embedder()
    print(f"Embedding backend: {getattr(app.state.embedder, 'name', 'unknown')}")

    print("Opening vector store...")
    app.state.collection = get_store()
    print(f"Vector store: {getattr(app.state.collection, 'name', 'chroma')}")

    # Lazy-load reranker on first use to reduce startup memory on free hosts.
    app.state.reranker = None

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
