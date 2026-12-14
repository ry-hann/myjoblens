"""Similarity search over the MYJobLens Chroma collection.

Built by ingestion/embed.py. The embedding model MUST match the one used
there: query and chunk vectors have to share a vector space or retrieval
silently returns nonsense.
"""
from __future__ import annotations

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "myjoblens_corpus"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# top_k is measured, not guessed. Prefill dominates on CPU: the model must
# read the whole retrieved context before it can emit a token, so latency
# tracks context size rather than answer length. Measured cold, with
# Ollama's prefix cache deliberately bypassed:
#     top_k=3 -> ~47 s, top_k=4 -> ~66 s, top_k=5 -> ~87 s
# 4 is the point where the retrieved set covers both salary framings the
# corpus uses (the RM 9,200/month median and the RM 90,000/year average)
# without paying for a fifth chunk.
DEFAULT_TOP_K = 4

def get_collection():
    """Open the persistent Chroma collection created by embed.py.

    Raises FileNotFoundError with an actionable message if the database
    has not been built yet.
    """
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"No ChromaDB at {CHROMA_DIR} — run `python ingestion\\embed.py` first."
        )
    return chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(
        name=COLLECTION_NAME
    )


def retrieve(query: str, top_k: int = DEFAULT_TOP_K, collection=None,
             model=None) -> list[dict]:
    """Return the top-k chunks most similar to `query`.

    `collection` and `model` are optional. Pass them in to reuse an
    already-loaded model; omit them for one-off use.

    `distance` is cosine distance (1 - similarity): lower is closer.
    """
    collection = collection if collection is not None else get_collection()
    model = model if model is not None else SentenceTransformer(EMBED_MODEL_NAME)

    qvec = model.encode([query], normalize_embeddings=True).tolist()[0]

    res = collection.query(
        query_embeddings=[qvec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    return [
        {
            "text": doc,
            "source": meta.get("source_file", "unknown"),
            "chunk_idx": meta.get("chunk_index", -1),
            "distance": round(float(dist), 4),
        }
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def format_context(hits: list[dict]) -> str:
    """Render retrieved chunks as the numbered [1]..[k] block the LLM cites."""
    return "\n\n".join(
        f"[{i}] (source: {h['source']}, chunk {h['chunk_idx']}, "
        f"distance {h['distance']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )