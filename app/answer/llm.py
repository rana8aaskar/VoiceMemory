"""LLM client (Groq) for generating grounded answers."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from groq import Groq


# Load .env so GROQ_API_KEY is available as an environment variable.
load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")


def get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
    return Groq(api_key=api_key)


def generate_answer(messages: list[dict], model: str = DEFAULT_MODEL) -> str:
    """Send messages to Groq and return the model's answer text."""
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,  # lower temperature = more focused/consistent answers
    )
    return response.choices[0].message.content or ""
