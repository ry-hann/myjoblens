"""FastAPI backend for MYJobLens.

POST /query  {"question": "..."}  ->  {"answer": "...", "sources": [...]}

The request pipeline:
    question
      -> retrieve()          (search ChromaDB for top-k relevant chunks)
      -> format_context()    (number them [1]..[k] with source filenames)
      -> build_messages()    (system prompt + context + question)
      -> generate()          (Ollama)
      -> JSON response with answer, sources, and latency

The embedding model and Chroma collection are loaded once at startup so
per-request cost is just the LLM call.
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from .llm import OLLAMA_MODEL, OllamaError, generate, health_check
from .prompts import SNAPSHOT_DATE, build_messages
from .retriever import (
    DEFAULT_TOP_K,
    EMBED_MODEL_NAME,
    format_context,
    get_collection,
    retrieve,
)

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="MYJobLens",
    description="RAG chatbot for Malaysian job-market questions.",
    version="0.1.0",
)

# Loaded once at startup. None means "not initialised yet" - the lazy
# fallback below handles the case where startup failed but Ollama came up
# later.
_model: SentenceTransformer | None = None
_collection = None

def _get_deps():
    """Return (collection, model), loading them on first use if needed."""
    global _model, _collection
    if _collection is None:
        _collection = get_collection()
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _collection, _model

@app.on_event("startup")
def load_models() -> None:
    """Warm the model and collection at startup, not on the first request."""
    try:
        _get_deps()
        print(f"Loaded corpus + embedding model ({EMBED_MODEL_NAME})")
    except Exception as exc:  # noqa: BLE001
        # Do not crash the server - /health will report the problem.
        print(f"WARNING: startup load failed: {exc}")

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=10)

class Source(BaseModel):
    index: int
    filename: str
    chunk: int
    distance: float
    excerpt: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int
    snapshot_date: str
    model: str

@app.get("/health")
def health() -> JSONResponse:
    """Service + dependency health. Used by the UI banner and deploy probes."""
    hc = health_check()
    corpus_ok = False
    chunk_count = 0
    try:
        col = get_collection()
        chunk_count = col.count()
        corpus_ok = chunk_count > 0
    except Exception as exc:  # noqa: BLE001
        hc["error"] = f"{hc.get('error')} | corpus: {exc}"
    status = 200 if (hc["available"] and corpus_ok) else 503
    return JSONResponse(
        status_code=status,
        content={
            "status": "ok" if status == 200 else "degraded",
            "ollama_available": hc["available"],
            "ollama_model": OLLAMA_MODEL,
            "installed_models": hc["models"],
            "corpus_chunks": chunk_count,
            "snapshot_date": SNAPSHOT_DATE,
            "error": hc.get("error"),
        },
    )

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    """Answer a question using the static MY job-market corpus."""
    started = time.perf_counter()
    try:
        collection, model = _get_deps()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"Corpus not available: {exc}. "
                   f"Run: python ingestion\\embed.py",
        ) from exc

    try:
        hits = retrieve(
            req.question, top_k=req.top_k,
            collection=collection, model=model,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Retrieval failed: {exc}"
        ) from exc

    context = format_context(hits)
    messages = build_messages(req.question, context)

    try:
        answer = generate(messages)
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)
    return QueryResponse(
        answer=answer,
        sources=[
            Source(
                index=i,
                filename=h["source"],
                chunk=h["chunk_idx"],
                distance=h["distance"],
                excerpt=h["text"][:300],
            )
            for i, h in enumerate(hits, start=1)
        ],
        latency_ms=latency_ms,
        snapshot_date=SNAPSHOT_DATE,
        model=OLLAMA_MODEL,
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)