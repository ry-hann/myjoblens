"""Streamlit chat interface for MYJobLens.

Talks to the FastAPI backend over HTTP (app/api.py) rather than importing
the pipeline directly, so the UI exercises the same code path that will be
deployed.

Run:
    python -m uvicorn app.api:app --port 8000     # terminal 1
    streamlit run app/ui.py                       # terminal 2

Streamlit reruns this whole script on every widget interaction, so the
API call lives inside a button handler and chat history is kept in
st.session_state.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import streamlit as st

from app.retriever import DEFAULT_TOP_K

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

SUGGESTED_QUESTIONS = [
    "What is the median salary for a data scientist in Malaysia?",
    "Which data pipeline tool is most in demand in Malaysian job ads?",
    "How many AI professionals does Malaysia need by 2030?",
    "How do I become a data scientist in Penang?",
]


def _get_json(url: str, payload: dict | None = None, timeout: int = 300):
    """Call the API and return parsed JSON, or raise a readable error."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url, data=data, headers=headers,
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def health() -> dict:
    """Fetch /health. Never raises - the banner shows whatever we get."""
    try:
        return _get_json(f"{API_BASE_URL}/health", timeout=10)
    except urllib.error.URLError:
        return {"status": "unreachable", "error": "API not running"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": str(exc)}


def ask(question: str, top_k: int = DEFAULT_TOP_K) -> dict:
    """POST /query. Raises on failure so the caller can show the error."""
    return _get_json(
        f"{API_BASE_URL}/query",
        payload={"question": question, "top_k": top_k},
        timeout=300,
    )


def render_sources(sources: list[dict]) -> None:
    """Show the retrieved chunks so the user can verify the answer."""
    for s in sources:
        st.markdown(
            f"**[{s['index']}]** `{s['filename']}` "
            f"(chunk {s['chunk']}, distance {s['distance']})"
        )
        st.caption(s["excerpt"])
        st.divider()


def main() -> None:
    st.set_page_config(
        page_title="MYJobLens - Malaysian Job Insights",
        page_icon="🇲🇾",
        layout="centered",
    )
    st.title("🇲🇾 MYJobLens")
    st.caption("Ask anything about Malaysian jobs: salary, demand, skills, trends.")

    # ---------- health banner ----------
    with st.sidebar:
        st.header("System status")
        if st.button("Refresh status"):
            st.session_state["_health"] = health()
        if "_health" not in st.session_state:
            st.session_state["_health"] = health()
        hc = st.session_state["_health"]

        if hc.get("status") == "ok":
            st.success("Ready")
            st.markdown(f"**Ollama:** `{hc.get('ollama_model')}`")
            st.markdown(f"**Corpus:** {hc.get('corpus_chunks')} chunks")
            st.markdown(f"**Snapshot:** {hc.get('snapshot_date')}")
        elif hc.get("status") == "degraded":
            st.warning("Degraded")
            st.markdown(f"**Ollama available:** {hc.get('ollama_available')}")
            st.markdown(f"**Corpus:** {hc.get('corpus_chunks')} chunks")
            if hc.get("error"):
                st.error(hc["error"])
        else:
            st.error("API unreachable")
            st.code("python -m uvicorn app.api:app --port 8000")

        st.divider()
        st.markdown(
            "### What you can ask\n\n"
            "- salary medians and ranges\n"
            "- which skills employers ask for most\n"
            "- sector trends and talent gaps"
        )

    # ---------- chat history ----------
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("Sources used"):
                        render_sources(msg["sources"])
                if msg.get("latency_ms"):
                    st.caption(f"{msg['latency_ms']:,} ms")
            else:
                st.markdown(msg["content"])

    # ---------- suggested questions ----------
    if not st.session_state["messages"]:
        st.markdown("**Try asking:**")
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED_QUESTIONS):
            with cols[i % 2]:
                if st.button(q, key=f"sugg_{i}", use_container_width=True):
                    st.session_state["pending"] = q
                    st.rerun()

    # ---------- input ----------
    question = st.chat_input("Ask about Malaysian job market data...")
    if question is None and "pending" in st.session_state:
        question = st.session_state.pop("pending")

    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching corpus and generating answer..."):
                try:
                    result = ask(question)
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode("utf-8", errors="ignore")[:300]
                    st.error(f"API error {exc.code}: {detail}")
                    st.stop()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Request failed: {exc}")
                    st.stop()

            st.markdown(result["answer"])
            with st.expander("Sources used"):
                render_sources(result["sources"])
            st.caption(
                f"{result['latency_ms']:,} ms "
                f"· snapshot {result['snapshot_date']}"
            )

        st.session_state["messages"].append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "latency_ms": result["latency_ms"],
        })


if __name__ == "__main__":
    main()
