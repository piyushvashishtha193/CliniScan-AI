"""
Single entry point for LLM calls: Gemini (cloud) or Ollama (local).
Every call is appended to a JSONL trace with timing and errors.
"""

import json
import logging
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from app.core import config
from app.core.config import (
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL,
    GEMINI_TIMEOUT,
    LLM_PROVIDER,
    LLM_TRACE_CONTENT,
    LLM_TRACE_FILE,
    OLLAMA_MODEL,
    OLLAMA_URL,
)
from app.core.logging import log_latency

logger = logging.getLogger(__name__)

PROVIDERS = ("gemini", "ollama")

# Overloaded / rate-limited calls are retried after 2 s and 4 s, then the next
# Gemini model in GEMINI_FALLBACK_MODELS is tried.
MAX_ATTEMPTS = 3
FALLBACK_ATTEMPTS = 2
RETRY_STATUS = {429, 500, 502, 503, 504}
BUSY = "The AI is busy right now. Please try again in a few minutes."

_client = None


class AIError(RuntimeError):
    """An AI step failed. The text is for the person on the page and never holds the technical error: that is in the log."""

    def __init__(self, message=BUSY):
        super().__init__(message)


def _get_client():
    """
    Create the Gemini client on first use, not on import, so the rest of the
    app (and the tests) still work when no API key is set.
    """
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            logger.error("Gemini API key is missing.")
            raise AIError("The Gemini API key is missing. Add GEMINI_API_KEY to .env.")
        from google import genai
        from google.genai import types

        # Without a limit a stuck call keeps the doctor waiting. After a timeout the next model is tried.
        _client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=int(GEMINI_TIMEOUT * 1000)))
    return _client


def _gemini(prompt, json_mode, schema, model, audio=None, timeout=None):
    # The JSON schema goes in the prompt, not response_schema: Gemini's
    # response_schema rejects fields with default values, which the SOAP schema uses.
    config = {"response_mime_type": "application/json"} if json_mode else {}
    if timeout:
        config["http_options"] = {"timeout": int(timeout * 1000)}
    contents = [{"text": prompt}, {"inline_data": {"data": audio, "mime_type": "audio/wav"}}] if audio else prompt
    response = _get_client().models.generate_content(model=model, contents=contents, config=config or None)
    if not response.text:
        # Blocked or cut off (e.g. a safety filter): say so instead of failing later on None.
        reason = getattr((response.candidates or [None])[0], "finish_reason", None) or "no text returned"
        raise RuntimeError(f"Gemini returned an empty reply ({reason})")
    return response.text


OLLAMA_MAX_ANSWER = 1800  # tokens
OLLAMA_MAX_CONTEXT = 16384  # tokens; what a 3B model and its context take in 4 GB


def _context_for(prompt):
    """
    How many tokens Ollama should make room for: the prompt and the answer. Its own default is 4096, and it drops the
    start of anything longer without saying so, which for a 10 minute visit is half the conversation.
    """
    needed = len(prompt) / 2.5 + 2000  # English and Hinglish have about 3 characters per token
    if needed > OLLAMA_MAX_CONTEXT:
        raise AIError("This conversation is too long for the local model. Use \"Cloud AI\" for it.")
    return next(size for size in (4096, 8192, 12288, OLLAMA_MAX_CONTEXT) if size >= needed)


def _ollama(prompt, json_mode, schema, model):
    import httpx

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        # A small model can repeat itself without end; no answer in this app is longer than about 1000 tokens
        "options": {"temperature": 0, "num_ctx": _context_for(prompt), "num_predict": OLLAMA_MAX_ANSWER},
    }
    if schema is not None:
        body["format"] = schema.model_json_schema()  # Ollama constrains output to this schema
    elif json_mode:
        body["format"] = "json"

    try:
        response = httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=300)
        response.raise_for_status()
    except httpx.ConnectError as e:
        raise AIError("Ollama isn't running on this computer. Start it, or choose \"Cloud AI\".") from e
    return response.json()["message"]["content"]


def problem(provider):
    """Why this provider can't be used right now, or None. Checked before a recording is processed."""
    if provider == "gemini":
        return None if GEMINI_API_KEY else "GEMINI_API_KEY is missing in .env, so the note can't be written."
    import httpx

    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=1.5).json()
    except Exception:
        return "Ollama isn't running, so the note can't be written locally. Start Ollama, or choose \"Cloud AI\"."
    if OLLAMA_MODEL not in {m.get("name") for m in tags.get("models", [])}:
        return f"The local model isn't installed. Run: ollama pull {OLLAMA_MODEL}"
    return None


def generate(prompt, stage="llm", json_mode=False, schema=None, provider=None, audio=None, timeout=None):
    """
    Send a prompt to the LLM and return the response text.

    json_mode: ask for JSON only (no markdown around it).
    schema: optional Pydantic model the reply should match (enforced by Ollama;
            for Gemini it should also be described in the prompt).
    provider: "gemini" or "ollama"; defaults to LLM_PROVIDER from .env.
    audio: WAV bytes that go with the prompt, only for Gemini and only from cloud_listening.py. They are not written to the trace.
    timeout: seconds for this call, if GEMINI_TIMEOUT is too short for it.

    Raises AIError, whose text can be shown on the page.
    """
    provider = provider or LLM_PROVIDER
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider {provider!r}")
    if provider == "gemini":
        call = partial(_gemini, audio=audio, timeout=timeout) if audio or timeout else _gemini
        candidates = [(call, m) for m in dict.fromkeys([GEMINI_MODEL, *GEMINI_FALLBACK_MODELS])]
    else:
        candidates = [(_ollama, OLLAMA_MODEL)]

    start = time.perf_counter()
    text, model, error, attempts = "", None, None, 0
    try:
        with log_latency(f"{stage}:{provider}"):
            text, model, attempts = _call_with_fallback(candidates, prompt, json_mode, schema)
        return text
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        logger.exception("LLM call failed.")
        raise _for_the_page(e) from e
    finally:
        _trace(stage, provider, model, time.perf_counter() - start, prompt, text, error, attempts)


def _for_the_page(error):
    if not config.DEMO_MODE:  # a visitor of the demo can't do anything about its setup
        if isinstance(error, AIError):
            return AIError(str(error))
        if getattr(error, "code", None) in (401, 403) or "api key" in str(error).lower():
            return AIError("Gemini didn't accept the API key. Check GEMINI_API_KEY in .env.")
    return AIError()


def _call_with_fallback(candidates, prompt, json_mode, schema):
    attempts, last_error = 0, None
    for i, (call, model) in enumerate(candidates):
        tries = MAX_ATTEMPTS if i == 0 else FALLBACK_ATTEMPTS
        for attempt in range(1, tries + 1):
            attempts += 1
            try:
                return call(prompt, json_mode, schema, model), model, attempts
            except Exception as e:
                last_error = e
                if i > 0 and getattr(e, "code", None) == 404:
                    logger.warning("Fallback model %s not available, skipping.", model)
                    break
                if not _is_temporary(e):
                    raise
                logger.warning("%s busy (%s), attempt %d.", model, getattr(e, "code", type(e).__name__), attempt)
                if _is_timeout(e) and (i < len(candidates) - 1 or config.DEMO_MODE):
                    break  # it already cost the full time limit: don't wait for the same model again
                if config.DEMO_MODE and getattr(e, "code", None) == 429:
                    break  # the visitors share one free limit, and it doesn't come back within seconds
                if attempt < tries:
                    time.sleep(2 ** attempt)
    raise last_error


def _is_temporary(error):
    """Gemini errors carry an HTTP status in .code; Ollama timeouts are httpx exceptions."""
    if getattr(error, "code", None) in RETRY_STATUS:
        return True
    return type(error).__name__ in {"ReadTimeout", "ConnectTimeout", "RemoteProtocolError"}


def _is_timeout(error):
    """The time limit ran out, noticed by us (httpx) or by Gemini (504)."""
    return getattr(error, "code", None) == 504 or type(error).__name__ in {"ReadTimeout", "ConnectTimeout"}


def _trace(stage, provider, model, seconds, prompt, response, error, attempts=1):
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "provider": provider,
        "model": model,
        "seconds": round(seconds, 2),
        "prompt_chars": len(prompt),
        "response_chars": len(response or ""),
        "attempts": attempts,
        "ok": error is None,
        "error": error,
    }
    if LLM_TRACE_CONTENT:
        record["prompt"] = prompt
        record["response"] = response
    try:
        path = Path(LLM_TRACE_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("Couldn't write LLM trace.", exc_info=True)


def read_trace(limit=50):
    """Most recent trace records, newest first."""
    path = Path(LLM_TRACE_FILE)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in reversed(lines) if line.strip()]
