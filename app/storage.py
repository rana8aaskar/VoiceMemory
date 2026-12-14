"""File storage: local disk (dev) or Supabase Storage (deployed).

Why this exists:
- On a server, local disk is wiped on redeploy, so uploaded audio and
  transcripts would vanish. Supabase Storage keeps them in managed object
  storage that outlives the app instance.
- Locally we keep everything under ``DATA_DIR`` so the app runs with no cloud.

Layout (mirrors ``DATA_DIR/users/<user_id>/<kind>/``):

    local:    DATA_DIR/users/<user_id>/<kind>/<filename>
    supabase: recordings/<user_id>/<filename>            (kind == "raw")
              artifacts/<user_id>/<kind>/<filename>      (transcripts | chunks)

The local folder is always used as a cache. When Supabase is configured, writes
are mirrored there and reads are pulled back into the cache on demand, so the
ingestion pipeline can keep operating on real files.

CLI:
    python -m app.storage check            # which backend + do buckets exist?
    python -m app.storage create-buckets   # create the two private buckets
    python -m app.storage migrate          # upload existing local files
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import quote

import httpx

from app.config import (
    SUPABASE_ARTIFACTS_BUCKET,
    SUPABASE_RECORDINGS_BUCKET,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
    USERS_DIR,
    user_dirs,
)

KINDS = ("raw", "transcripts", "chunks")

# Temp files the pipeline creates for conversion; never persist these.
_TEMP_SUFFIXES = (".transcribe.mp3", ".diarize.wav")


class StorageError(RuntimeError):
    pass


def _settings() -> tuple[str, str] | None:
    if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY:
        return SUPABASE_URL.rstrip("/"), SUPABASE_SERVICE_ROLE_KEY
    return None


class LocalStorage:
    """Files live only on the local disk (the default for development)."""

    name = "local"

    def save(self, user_id: str, kind: str, filename: str, data: bytes) -> Path:
        path = user_dirs(user_id)[kind] / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def upload_file(self, user_id: str, kind: str, filename: str) -> None:
        return  # local disk is already the source of truth

    def ensure_local(self, user_id: str, kind: str, filename: str) -> Path | None:
        path = user_dirs(user_id)[kind] / filename
        return path if path.exists() else None

    def list_files(self, user_id: str, kind: str) -> list[str]:
        folder = user_dirs(user_id)[kind]
        if not folder.exists():
            return []
        return sorted(p.name for p in folder.iterdir() if p.is_file())

    def delete(self, user_id: str, kind: str, filename: str) -> bool:
        path = user_dirs(user_id)[kind] / filename
        if path.exists():
            path.unlink()
            return True
        return False


class SupabaseStorage(LocalStorage):
    """Keeps the durable copy in Supabase Storage, with a local cache."""

    name = "supabase"

    def __init__(self) -> None:
        cfg = _settings()
        if not cfg:
            raise StorageError(
                "Supabase storage requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY"
            )
        base, key = cfg
        self.base = base + "/storage/v1"
        self.key = key
        self._client = httpx.Client(timeout=60.0)

    # --- low-level helpers ---------------------------------------------
    def _headers(self) -> dict[str, str]:
        return {"apikey": self.key, "Authorization": f"Bearer {self.key}"}

    def _bucket(self, kind: str) -> str:
        return SUPABASE_RECORDINGS_BUCKET if kind == "raw" else SUPABASE_ARTIFACTS_BUCKET

    def _key(self, user_id: str, kind: str, filename: str) -> str:
        if kind == "raw":
            return f"{user_id}/{filename}"
        return f"{user_id}/{kind}/{filename}"

    def _url(self, bucket: str, key: str) -> str:
        return f"{self.base}/object/{bucket}/{quote(key, safe='/')}"

    def _is_not_found(self, resp: httpx.Response) -> bool:
        # Supabase Storage sometimes returns HTTP 400 with a 404/not_found body.
        if 200 <= resp.status_code < 300:
            return False
        if resp.status_code == 404:
            return True
        try:
            body = resp.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return False
        msg = str(body.get("message") or body.get("error") or "").lower()
        code = str(body.get("code") or "").lower()
        return (
            str(body.get("statusCode")) == "404"
            or "not found" in msg
            or "nosuchkey" in code
            or "nosuchbucket" in code
        )

    def _fail(self, resp: httpx.Response, action: str) -> None:
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text
        raise StorageError(f"Supabase storage {action} failed ({resp.status_code}): {detail}")

    # --- Storage API ----------------------------------------------------
    def save(self, user_id: str, kind: str, filename: str, data: bytes) -> Path:
        path = super().save(user_id, kind, filename, data)  # write local cache
        self._upload(user_id, kind, filename, data)
        return path

    def upload_file(self, user_id: str, kind: str, filename: str) -> None:
        path = user_dirs(user_id)[kind] / filename
        if path.exists():
            self._upload(user_id, kind, filename, path.read_bytes())

    def _upload(self, user_id: str, kind: str, filename: str, data: bytes) -> None:
        bucket = self._bucket(kind)
        resp = self._client.post(
            self._url(bucket, self._key(user_id, kind, filename)),
            headers={
                **self._headers(),
                "x-upsert": "true",
                "content-type": "application/octet-stream",
            },
            content=data,
        )
        if resp.status_code in (200, 201):
            return
        if "bucket not found" in resp.text.lower():
            raise StorageError(
                f"Storage bucket '{bucket}' does not exist. "
                "Create it in Supabase -> Storage (private), "
                "or run: python -m app.storage create-buckets"
            )
        self._fail(resp, "upload")

    def ensure_local(self, user_id: str, kind: str, filename: str) -> Path | None:
        path = user_dirs(user_id)[kind] / filename
        if path.exists():
            return path
        resp = self._client.get(
            self._url(self._bucket(kind), self._key(user_id, kind, filename)),
            headers=self._headers(),
        )
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400 and self._is_not_found(resp):
            return None
        if resp.status_code != 200:
            self._fail(resp, "download")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
        return path

    def list_files(self, user_id: str, kind: str) -> list[str]:
        bucket = self._bucket(kind)
        prefix = f"{user_id}/" if kind == "raw" else f"{user_id}/{kind}/"
        names: list[str] = []
        offset = 0
        while True:
            resp = self._client.post(
                f"{self.base}/object/list/{bucket}",
                headers={**self._headers(), "content-type": "application/json"},
                json={"prefix": prefix, "limit": 1000, "offset": offset},
            )
            if resp.status_code == 404:
                return []
            if resp.status_code != 200:
                self._fail(resp, "list")
            batch = resp.json() or []
            for obj in batch:
                name = (obj.get("name") or "").split("/")[-1]
                if name:
                    names.append(name)
            if len(batch) < 1000:
                break
            offset += 1000
        return sorted(names)

    def delete(self, user_id: str, kind: str, filename: str) -> bool:
        resp = self._client.request(
            "DELETE",
            f"{self.base}/object/{self._bucket(kind)}",
            headers={**self._headers(), "content-type": "application/json"},
            json={"prefixes": [self._key(user_id, kind, filename)]},
        )
        if resp.status_code not in (200, 204):
            # Treat missing object as already-deleted.
            if self._is_not_found(resp):
                return super().delete(user_id, kind, filename)
            self._fail(resp, "delete")
        return super().delete(user_id, kind, filename)  # drop local cache too


# --- factory ------------------------------------------------------------
_storage: LocalStorage | None = None


def get_storage() -> LocalStorage:
    global _storage
    if _storage is None:
        _storage = SupabaseStorage() if _settings() else LocalStorage()
    return _storage


def reset_storage() -> None:
    global _storage
    _storage = None


# --- convenience used across the app -----------------------------------
def save_upload(user_id: str, filename: str, data: bytes) -> Path:
    return get_storage().save(user_id, "raw", filename, data)


def ensure_local(user_id: str, kind: str, filename: str) -> Path | None:
    return get_storage().ensure_local(user_id, kind, filename)


def upload_file(user_id: str, kind: str, filename: str) -> None:
    if filename.endswith(_TEMP_SUFFIXES):
        return
    get_storage().upload_file(user_id, kind, filename)


def list_files(user_id: str, kind: str) -> list[str]:
    return get_storage().list_files(user_id, kind)


def delete_recording_files(user_id: str, recording_id: str) -> list[str]:
    """Delete every stored file that belongs to one recording (all kinds)."""
    storage = get_storage()
    deleted: list[str] = []
    prefix = f"{recording_id}."
    for kind in KINDS:
        for name in storage.list_files(user_id, kind):
            if not name.startswith(prefix):
                continue
            try:
                storage.delete(user_id, kind, name)
                deleted.append(name)
            except StorageError as e:
                print(f"[storage] could not delete {kind}/{name}: {e}")
    return deleted


# --- CLI ----------------------------------------------------------------
def _cmd_check() -> None:
    storage = get_storage()
    print(f"Storage backend: {storage.name}")
    if storage.name == "local":
        print("  Set SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY to use Supabase Storage.")
        return
    for bucket in (SUPABASE_RECORDINGS_BUCKET, SUPABASE_ARTIFACTS_BUCKET):
        resp = storage._client.get(
            f"{storage.base}/bucket/{bucket}", headers=storage._headers()
        )
        if resp.status_code == 200:
            print(f"  bucket {bucket!r}: exists")
        else:
            print(f"  bucket {bucket!r}: MISSING (status {resp.status_code})")


def _cmd_create_buckets() -> None:
    storage = get_storage()
    if storage.name == "local":
        print("Local backend; nothing to create.")
        return
    for bucket in (SUPABASE_RECORDINGS_BUCKET, SUPABASE_ARTIFACTS_BUCKET):
        resp = storage._client.post(
            f"{storage.base}/bucket",
            headers={**storage._headers(), "content-type": "application/json"},
            json={"id": bucket, "name": bucket, "public": False},
        )
        if resp.status_code in (200, 201):
            print(f"created bucket {bucket!r} (private)")
        elif "already exists" in resp.text.lower() or resp.status_code == 409:
            print(f"bucket {bucket!r} already exists")
        else:
            print(f"could not create {bucket!r}: {resp.status_code} {resp.text}")


def _cmd_migrate() -> None:
    storage = get_storage()
    if storage.name == "local":
        print("Local backend; nothing to migrate.")
        return
    if not USERS_DIR.exists():
        print(f"No user data folder: {USERS_DIR}")
        return

    count = 0
    for user_dir in sorted(USERS_DIR.iterdir()):
        if not user_dir.is_dir():
            continue
        user_id = user_dir.name
        for kind in KINDS:
            folder = user_dir / kind
            if not folder.exists():
                continue
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.name.endswith(_TEMP_SUFFIXES):
                    continue
                storage.upload_file(user_id, kind, path.name)
                count += 1
                print(f"  uploaded {kind}/{path.name}")
    print(f"Migrated {count} file(s) to Supabase Storage.")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        _cmd_check()
    elif cmd == "create-buckets":
        _cmd_create_buckets()
    elif cmd == "migrate":
        _cmd_migrate()
    else:
        print("Usage: python -m app.storage [check|create-buckets|migrate]")
        sys.exit(1)


if __name__ == "__main__":
    main()
