"""Database access layer: Postgres when configured, SQLite otherwise.

Why a thin layer instead of an ORM:
- The app only needs a handful of queries.
- Local development keeps working with SQLite (no Docker, no network).
- Production points at Supabase Postgres by setting DATABASE_URL.

The one difference callers must know about is placeholders:
we write SQL with ``%s`` and this module rewrites it to ``?`` for SQLite.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from app.config import DATABASE_URL, DB_PATH


def using_postgres() -> bool:
    return DATABASE_URL is not None


def backend_name() -> str:
    return "postgres" if using_postgres() else "sqlite"


def _connect_postgres():
    import psycopg
    from psycopg.rows import dict_row

    kwargs: dict[str, Any] = {
        "row_factory": dict_row,
        "connect_timeout": 10,
        # Disable automatic prepared statements so this also works through a
        # transaction pooler (port 6543) if we switch to one later.
        "prepare_threshold": None,
    }
    # Supabase requires TLS; add it only if the URL doesn't already say.
    if "sslmode=" not in DATABASE_URL:
        kwargs["sslmode"] = "require"
    return psycopg.connect(DATABASE_URL, **kwargs)


def _connect_sqlite():
    import sqlite3

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def get_conn() -> Iterator[Any]:
    """Yield a DB connection, closing it afterwards."""
    conn = _connect_postgres() if using_postgres() else _connect_sqlite()
    try:
        yield conn
    finally:
        conn.close()


def _prepare_sql(sql: str) -> str:
    # SQLite uses qmark placeholders; every other query in the app is portable.
    return sql if using_postgres() else sql.replace("%s", "?")


def execute(conn, sql: str, params: tuple = ()):
    """Run a statement and return the cursor (caller commits if needed)."""
    if using_postgres():
        cur = conn.cursor()
        cur.execute(sql, params)
        return cur
    return conn.execute(_prepare_sql(sql), params)


def fetchone(conn, sql: str, params: tuple = ()) -> dict | None:
    cur = execute(conn, sql, params)
    row = cur.fetchone()
    if row is None:
        return None
    return dict(row)


def fetchall(conn, sql: str, params: tuple = ()) -> list[dict]:
    cur = execute(conn, sql, params)
    return [dict(r) for r in cur.fetchall()]


def main() -> None:
    """Quick connectivity check: python -m app.db"""
    print(f"Backend: {backend_name()}")
    if using_postgres():
        target = DATABASE_URL.split("@")[-1]  # host/db only, never the password
        print(f"Target : {target}")
    else:
        print(f"Target : {DB_PATH}")

    with get_conn() as conn:
        if using_postgres():
            row = fetchone(conn, "SELECT version() AS version")
        else:
            row = fetchone(conn, "SELECT sqlite_version() AS version")
        print(f"Version: {row['version'] if row else 'unknown'}")
    print("Connection OK")


if __name__ == "__main__":
    main()
