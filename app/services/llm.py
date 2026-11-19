"""
LLM provider layer. Every LLM call in the project goes through generate().

Gemini for now. The local Ollama fallback (offline privacy mode) will be
added here too, so the rest of the code never talks to a provider directly.
"""

import logging

from google import genai

from app.core.config import GEMINI_API_KEY, GEMINI_MODEL
from app.core.logging import log_latency

logger = logging.getLogger(__name__)

_client = None


def _get_client():
    """
    Create the client on first use, not on import, so the rest of the app
    (and the tests) still work when no API key is set.
    """
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            logger.error("Gemini API key is missing.")
            raise ValueError("Gemini API key is missing. Add GEMINI_API_KEY to .env")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def generate(prompt, stage="llm"):
    """Send a prompt to the LLM and return the response text."""
    try:
        with log_latency(stage):
            response = _get_client().models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
        return response.text
    except Exception:
        logger.exception("LLM call failed.")
        raise
