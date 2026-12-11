"""Google ID token verification."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token


load_dotenv()


def verify_google_id_token(credential: str) -> dict:
    client_id = os.getenv("GOOGLE_CLIENT_ID")
    if not client_id:
        raise RuntimeError("GOOGLE_CLIENT_ID is not set in .env")

    request = google_requests.Request()
    payload = id_token.verify_oauth2_token(credential, request, client_id)

    # Basic checks
    if not payload.get("sub"):
        raise ValueError("Google token missing subject")
    if not payload.get("email"):
        raise ValueError("Google token missing email")

    return payload
