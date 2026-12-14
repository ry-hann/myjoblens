"""Ollama client for MYJobLens.

A thin wrapper around Ollama's HTTP API. Takes a list of chat messages
(OpenAI-style dicts, as produced by app/prompts.py) and returns the
model's answer.

Kept separate from app/api.py so the LLM provider can be swapped without
touching HTTP serving or retrieval logic.

Uses only the standard library (urllib) to avoid an extra dependency.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")

# CPU inference on a 3B model runs at ~10-25 tokens/sec on this machine.
# A ~70-token answer over a ~4000-token context takes ~7 seconds warm;
# a contended CPU (e.g. a free cloud host) can take 3-4x longer.
# The timeout guards against a hung server, not a slow one, so keep it
# generous.
DEFAULT_TIMEOUT = 300
DEFAULT_TIMEOUT = 300

# Cap generation so a verbose prompt cannot run away.
MAX_TOKENS = 300

class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable, missing, or returns an error."""

def health_check() -> dict:
    """Check that the Ollama server is up and the model is available.

    Returns {"available": bool, "models": [names], "error": str|None}.
    Never raises - used by /health and by the UI banner.
    """
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/tags", method="GET"
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        return {
            "available": OLLAMA_MODEL in models,
            "models": models,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "models": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

def generate(messages: list[dict], temperature: float = 0.1) -> str:
    """Send messages to Ollama and return the answer text.

    temperature defaults to 0.1 (near-deterministic) because this is a
    factual Q&A bot: we want the model to stay close to the retrieved
    context, not to be creative. Raise it if you ever want variation.

    Raises OllamaError with an actionable message on failure.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": MAX_TOKENS,
        },
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=DEFAULT_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        if "model" in body.lower() and "not found" in body.lower():
            raise OllamaError(
                f"Model '{OLLAMA_MODEL}' is not installed. "
                f"Run: ollama pull {OLLAMA_MODEL}"
            ) from exc
        raise OllamaError(f"Ollama HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. "
            f"Is it running? Start it with: ollama serve"
        ) from exc

    answer = data.get("message", {}).get("content", "").strip()
    if not answer:
        raise OllamaError("Ollama returned an empty answer.")
    return answer

if __name__ == "__main__":
    # Quick manual check: python -m app.llm
    hc = health_check()
    print("health:", hc)
    if not hc["available"]:
        print(f"Model '{OLLAMA_MODEL}' not in {hc['models']}")
        print(f"Run: ollama pull {OLLAMA_MODEL}")
    else:
        from .prompts import build_messages
        msgs = build_messages(
            "What is the median salary for a data scientist in Malaysia?",
            "[1] (source: seekers_ai_engineering_careers_2026.md, chunk 2, "
            "distance 0.27)\n"
            "3. Data Scientist / ML Engineer - the model builders. What they do: "
            "Frame problems, build and evaluate machine-learning models. Core "
            "skills: TensorFlow (31 postings), PyTorch (28), scikit-learn, "
            "strong Python, and solid statistics. Typical pay: median "
            "RM 9,200/month (based on 29 postings). The highest median of any "
            "technical role in our dataset.",
        )
        print("\n--- answer ---")
        print(generate(msgs))