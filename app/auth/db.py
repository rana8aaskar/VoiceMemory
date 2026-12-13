"""User store: Postgres when DATABASE_URL is set, SQLite otherwise.

Table is named ``app_users`` (not ``users``) to avoid colliding with
Supabase's built-in ``auth.users`` table.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.db import execute, fetchone, get_conn, using_postgres


TABLE = "app_users"
_COLUMNS = "id, email, name, picture, created_at"


def init_db() -> None:
    with get_conn() as conn:
        execute(
            conn,
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                id TEXT PRIMARY KEY,
                email TEXT,
                name TEXT,
                picture TEXT,
                created_at TEXT NOT NULL
            )
            """,
        )
        if using_postgres():
            # Deny-by-default for Supabase's API roles (anon/authenticated).
            # Our backend connects as the table owner, which bypasses RLS.
            execute(conn, f"ALTER TABLE {TABLE} ENABLE ROW LEVEL SECURITY")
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
        execute(
            conn,
            f"""
            INSERT INTO {TABLE} ({_COLUMNS})
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT(id) DO UPDATE SET
                email=excluded.email,
                name=excluded.name,
                picture=excluded.picture
            """,
            (user["id"], user["email"], user["name"], user["picture"], user["created_at"]),
        )
        conn.commit()
        row = fetchone(
            conn,
            f"SELECT {_COLUMNS} FROM {TABLE} WHERE id = %s",
            (user["id"],),
        )
    return row or user


def get_user_by_id(user_id: str) -> dict | None:
    init_db()
    with get_conn() as conn:
        return fetchone(
            conn,
            f"SELECT {_COLUMNS} FROM {TABLE} WHERE id = %s",
            (user_id,),
        )
