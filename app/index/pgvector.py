"""pgvector-backed chunk store.

Why this exists:
- Chroma keeps vectors in a local folder, which is lost on redeploy.
- Postgres + pgvector keeps them in the managed database instead.

This class deliberately mirrors the small part of the Chroma API the app uses
(``get`` / ``query`` / ``add`` / ``delete``), so retrieval and indexing code
does not need a second code path.
"""

from __future__ import annotations

from typing import Any

from psycopg.types.json import Jsonb

from app.config import EMBEDDING_DIM
from app.db import execute, fetchall, get_conn, using_postgres


TABLE = "chunks"

# Metadata keys -> real column names ("end" is reserved in Postgres).
_COL_MAP = {
    "id": "id",
    "user_id": "user_id",
    "recording_id": "recording_id",
    "start": "start_s",
    "end": "end_s",
    "recorded_ts": "recorded_ts",
    "recorded_at": "recorded_at",
    "title": "title",
    "speakers": "speakers",
}

_OPS = {"$eq": "=", "$ne": "!=", "$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}

_SELECT = (
    "id, user_id, recording_id, start_s, end_s, recorded_ts, "
    "recorded_at, title, speakers, document, metadata"
)


def _vec(values) -> str:
    """Format a Python vector as a pgvector literal."""
    return "[" + ",".join(f"{float(v):.7f}" for v in values) + "]"


def _where(where: dict | None) -> tuple[str, list]:
    """Translate a Chroma-style filter dict into SQL + params."""
    if not where:
        return "", []

    if "$and" in where or "$or" in where:
        joiner = " AND " if "$and" in where else " OR"
        parts: list[str] = []
        params: list = []
        for sub in where.get("$and") or where.get("$or") or []:
            frag, vals = _where(sub)
            if frag:
                parts.append(f"({frag})")
                params.extend(vals)
        return joiner.join(parts), params

    parts = []
    params = []
    for key, value in where.items():
        col = _COL_MAP.get(key)
        if col is None:
            raise ValueError(f"Unsupported filter field: {key}")
        if isinstance(value, dict):
            for op, op_value in value.items():
                sql_op = _OPS.get(op)
                if sql_op is None:
                    raise ValueError(f"Unsupported operator: {op}")
                parts.append(f"{col} {sql_op} %s")
                params.append(op_value)
        else:
            parts.append(f"{col} = %s")
            params.append(value)
    return " AND ".join(parts), params


def _row_to_meta(row: dict) -> dict:
    meta = dict(row.get("metadata") or {})
    meta["user_id"] = row["user_id"]
    meta["recording_id"] = row["recording_id"]
    meta["start"] = row["start_s"]
    meta["end"] = row["end_s"]
    meta["recorded_ts"] = row["recorded_ts"]
    if row.get("recorded_at") is not None:
        meta["recorded_at"] = row["recorded_at"]
    if row.get("title") is not None:
        meta["title"] = row["title"]
    if row.get("speakers") is not None:
        meta["speakers"] = row["speakers"]
    return meta


class PgVectorStore:
    """Chroma-compatible store backed by a Postgres ``chunks`` table."""

    name = "pgvector"

    def __init__(self) -> None:
        if not using_postgres():
            raise RuntimeError("PgVectorStore requires DATABASE_URL")
        self.init_schema()

    # --- schema ---------------------------------------------------------
    def init_schema(self) -> None:
        with get_conn() as conn:
            try:
                execute(conn, "CREATE EXTENSION IF NOT EXISTS vector")
            except Exception as e:  # already enabled by a superuser is fine
                print(f"[pgvector] could not create extension (ok if present): {e}")

            execute(
                conn,
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE} (
                    id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    recording_id TEXT NOT NULL,
                    start_s DOUBLE PRECISION NOT NULL DEFAULT 0,
                    end_s DOUBLE PRECISION NOT NULL DEFAULT 0,
                    recorded_ts BIGINT NOT NULL DEFAULT 0,
                    recorded_at TEXT,
                    title TEXT,
                    speakers TEXT,
                    document TEXT NOT NULL,
                    embedding vector({EMBEDDING_DIM}) NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    -- Scoped by user: two users may upload a file with the same name.
                    PRIMARY KEY (user_id, id)
                )
                """,
            )

            # If the active embedder changed (e.g. local 384 -> OpenAI 1536),
            # widen/change the vector column. Existing rows are dropped from the
            # index because they must be rebuilt with the new embedder anyway.
            row = execute(
                conn,
                """
                SELECT a.atttypmod AS dim
                FROM pg_attribute a
                WHERE a.attrelid = %s::regclass
                  AND a.attname = 'embedding'
                  AND NOT a.attisdropped
                """,
                (TABLE,),
            ).fetchone()
            existing_dim = row["dim"] if row is not None else None
            if existing_dim is not None and existing_dim != EMBEDDING_DIM:
                print(f"[pgvector] embedding dim changed ({existing_dim} -> {EMBEDDING_DIM}); clearing chunks")
                execute(conn, f"DELETE FROM {TABLE}")
                execute(conn, f"DROP INDEX IF EXISTS {TABLE}_embedding_idx")
                execute(conn, f"ALTER TABLE {TABLE} ALTER COLUMN embedding TYPE vector({EMBEDDING_DIM})")
                conn.commit()

            execute(conn, f"CREATE INDEX IF NOT EXISTS {TABLE}_user_id_idx ON {TABLE} (user_id)")
            execute(conn, f"CREATE INDEX IF NOT EXISTS {TABLE}_recording_id_idx ON {TABLE} (recording_id)")
            execute(
                conn,
                f"CREATE INDEX IF NOT EXISTS {TABLE}_embedding_idx "
                f"ON {TABLE} USING hnsw (embedding vector_cosine_ops)",
            )
            # Deny-by-default for the public API roles; the backend is the owner.
            execute(conn, f"ALTER TABLE {TABLE} ENABLE ROW LEVEL SECURITY")
            conn.commit()

    # --- Chroma-compatible API -----------------------------------------
    def get(self, ids=None, where=None, include=None) -> dict[str, list]:
        clauses: list[str] = []
        params: list[Any] = []
        if ids:
            clauses.append("id = ANY(%s)")
            params.append(list(ids))
        frag, vals = _where(where)
        if frag:
            clauses.append(frag)
            params.extend(vals)

        sql = f"SELECT {_SELECT} FROM {TABLE}"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        with get_conn() as conn:
            rows = fetchall(conn, sql, tuple(params))

        return {
            "ids": [r["id"] for r in rows],
            "documents": [r["document"] for r in rows],
            "metadatas": [_row_to_meta(r) for r in rows],
        }

    def query(self, query_embeddings, n_results: int = 5, include=None, where=None) -> dict[str, list]:
        clauses: list[str] = []
        params: list[Any] = [_vec(query_embeddings[0])]
        frag, vals = _where(where)
        if frag:
            clauses.append(frag)
            params.extend(vals)
        params.append(int(n_results))

        sql = (
            f"SELECT {_SELECT}, embedding <=> %s::vector AS distance "
            f"FROM {TABLE}"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY distance ASC LIMIT %s"

        with get_conn() as conn:
            rows = fetchall(conn, sql, tuple(params))

        return {
            "ids": [[r["id"] for r in rows]],
            "documents": [[r["document"] for r in rows]],
            "metadatas": [[_row_to_meta(r) for r in rows]],
            "distances": [[float(r["distance"]) for r in rows]],
        }

    def add(self, ids, documents, embeddings, metadatas) -> None:
        if not ids:
            return

        records = []
        for i, chunk_id in enumerate(ids):
            meta = metadatas[i] or {}
            records.append(
                (
                    chunk_id,
                    meta.get("user_id") or "",
                    meta.get("recording_id") or "",
                    float(meta.get("start") or 0.0),
                    float(meta.get("end") or 0.0),
                    int(meta.get("recorded_ts") or 0),
                    meta.get("recorded_at"),
                    meta.get("title"),
                    meta.get("speakers"),
                    documents[i],
                    _vec(embeddings[i]),
                    Jsonb(meta),
                )
            )

        sql = f"""
            INSERT INTO {TABLE}
                (id, user_id, recording_id, start_s, end_s, recorded_ts,
                 recorded_at, title, speakers, document, embedding, metadata)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
            ON CONFLICT (user_id, id) DO UPDATE SET
                user_id = excluded.user_id,
                recording_id = excluded.recording_id,
                start_s = excluded.start_s,
                end_s = excluded.end_s,
                recorded_ts = excluded.recorded_ts,
                recorded_at = excluded.recorded_at,
                title = excluded.title,
                speakers = excluded.speakers,
                document = excluded.document,
                embedding = excluded.embedding,
                metadata = excluded.metadata
        """
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, records)
            conn.commit()

    def delete(self, ids=None, where=None) -> None:
        clauses: list[str] = []
        params: list[Any] = []
        if ids:
            clauses.append("id = ANY(%s)")
            params.append(list(ids))
        frag, vals = _where(where)
        if frag:
            clauses.append(frag)
            params.extend(vals)

        if not clauses:
            raise ValueError("Refusing to delete all rows without a filter")

        sql = f"DELETE FROM {TABLE} WHERE " + " AND ".join(clauses)
        with get_conn() as conn:
            execute(conn, sql, tuple(params))
            conn.commit()

    def count(self) -> int:
        with get_conn() as conn:
            rows = fetchall(conn, f"SELECT count(*) AS n FROM {TABLE}")
        return int(rows[0]["n"]) if rows else 0
