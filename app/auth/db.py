"""Tiny SQLite user store."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "app.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT,
                name TEXT,
                picture TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def upsert_google_user(profile: dict) -> dict:
    init_db()
    user = {
        "id": profile["sub"],
        "email": profile.get("email"),
        "name": profile.get("name"),
        "picture": profile.get("picture"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO users (id, email, name, picture, created_at)
            VALUES (:id, :email, :name, :picture, :created_at)
            ON CONFLICT(id) DO UPDATE SET
                email=excluded.email,
                name=excluded.name,
                picture=excluded.picture
            """,
            user,
        )
        conn.commit()
        row = conn.execute("SELECT id, email, name, picture, created_at FROM users WHERE id = ?", (user["id"],)).fetchone()
    return dict(row)


def get_user_by_id(user_id: str) -> dict | None:
    init_db()
    with get_conn() as conn:
        row = conn.execute("SELECT id, email, name, picture, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None
