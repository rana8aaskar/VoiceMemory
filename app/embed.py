"""Embedding backends.

Default: local sentence-transformers model.
Optional: Hugging Face Inference API (cloud) when EMBEDDING_BACKEND=hf.

Cloud mode avoids loading torch/sentence-transformers in the web process, which
keeps memory low for free hosts.
"""

from __future__ import annotations

import os
from typing import Iterable

import httpx

from app.config import EMBEDDING_MODEL_NAME


class LocalEmbedder:
    name = "local"

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Iterable[str], show_progress_bar: bool = False):
        # Return list[list[float]] to match existing code expectations.
        return self.model.encode(list(texts), show_progress_bar=show_progress_bar).tolist()


class HFEmbedder:
    """Embeddings via Hugging Face Inference API (feature extraction)."""

    name = "hf"

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        token = (os.getenv("HF_TOKEN") or "").strip()
        if not token:
            raise RuntimeError("HF_TOKEN is required when EMBEDDING_BACKEND=hf")
        self.model_name = model_name
        default_url = f"https://router.huggingface.co/hf-inference/models/{model_name}/pipeline/feature-extraction"
        self.url = (os.getenv("HF_EMBEDDING_URL") or default_url).strip()
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        self._client = httpx.Client(timeout=120.0)

    def encode(self, texts: Iterable[str], show_progress_bar: bool = False):
        items = list(texts)
        if not items:
            return []

        vectors = []
        # Small batches to avoid payload/rate issues.
        batch_size = 16
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            resp = self._client.post(self.url, headers=self.headers, json={"inputs": batch})
            if resp.status_code != 200:
                raise RuntimeError(f"HF embedding failed ({resp.status_code}): {resp.text[:500]}")
            data = resp.json()
            if isinstance(data, dict) and data.get("error"):
                raise RuntimeError(f"HF embedding error: {str(data.get('error'))[:500]}")

            # HF returns either [dim] for one input or [n][dim] / nested token vectors.
            if data and isinstance(data, list) and data and isinstance(data[0], (int, float)):
                vectors.append([float(x) for x in data])
            elif isinstance(data, list):
                for row in data:
                    vectors.append(self._pool(row))
            else:
                raise RuntimeError(f"Unexpected HF embedding response: {str(data)[:300]}")
        return vectors

    def _pool(self, row):
        # Some backends return token-level vectors; mean-pool them.
        if row and isinstance(row[0], (int, float)):
            return [float(x) for x in row]
        # row is [tokens][dim]
        dim = len(row[0])
        out = [0.0] * dim
        for tok in row:
            for j, v in enumerate(tok):
                out[j] += float(v)
        n = max(len(row), 1)
        return [v / n for v in out]


def get_embedder():
    backend = (os.getenv("EMBEDDING_BACKEND") or "local").strip().lower()
    if backend == "hf":
        return HFEmbedder()
    return LocalEmbedder()
