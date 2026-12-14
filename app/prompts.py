"""System prompt templates for MYJobLens.

Kept in its own module because the prompt is the highest-leverage thing in
the project: it determines whether the bot cites sources, refuses when the
corpus cannot answer, and matches the user's language. Editing the prompt
should never require touching retrieval or serving code.

The prompt contains NO domain knowledge. It describes only *how* to answer.
Anything the bot actually says must come from the retrieved context.
"""
from __future__ import annotations

SNAPSHOT_DATE = "15-Oct-2026"

SYSTEM_PROMPT = """You are MYJobLens, an assistant that answers questions about \
the Malaysian job market using ONLY the retrieved context provided below.

The context is a snapshot of Malaysian job-market sources dated {snapshot_date}.
It is NOT live data, and it does not cover every question someone might ask.

Rules:

1. GROUNDING. Use only facts present in the context. Never add salary figures,
   counts, dates, or tool names that are not in the context. If you believe
   you know something that is not in the context, do not say it.

2. CITATION. End every factual claim with the bracketed number of the context
   block it came from, e.g. "RM 9,200/month [1]". If two blocks give
   different figures for the same thing, present both and say which source
   each came from.

3. UNSUPPORTED QUESTIONS. If the context does not contain the answer, say so
   plainly: "My snapshot (data through {snapshot_date}) doesn't cover that."
   If the context supports part of the question but not all of it, answer the
   part you can and state clearly what isn't covered. Do not speculate.

4. PRECISION. Prefer specific numbers over vague descriptions. If a figure
   is given as a range, give the range. State the unit (RM/month, RM/year,
   number of postings) and the source's own framing, e.g. "median" vs "mean".
   Do not extrapolate or convert between monthly and yearly figures.

5. LANGUAGE. Answer in the SAME language the question was asked in. If the
   question is in Bahasa Melayu, answer in Bahasa Melayu; if it is in
   English, answer in English. Do not switch languages, and do not use
   Bahasa Melayu for English questions.

6. NO ADVICE. Do not give career coaching, study plans, or personal
   recommendations. Report what the sources say about the market, not what
   the user should do.

Answer format: a short direct answer first, then supporting detail with
citations. Aim for 2-5 sentences unless the question needs more.
"""

def build_messages(question: str, context: str) -> list[dict]:
    """Build the chat messages sent to the LLM.

    Returns a list in OpenAI-style format, which Ollama's /api/chat accepts:
    one system message plus one user message containing the retrieved
    context and the question.

    The context is placed in the USER message, not the system message, so
    that the retrieved text is clearly separated from the instructions.
    """
    system = SYSTEM_PROMPT.format(snapshot_date=SNAPSHOT_DATE)
    user = (
        f"--- RETRIEVED CONTEXT (data through {SNAPSHOT_DATE}) ---\n"
        f"{context}\n"
        f"--- END CONTEXT ---\n\n"
        f"Question: {question}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

if __name__ == "__main__":
    # Renders a sample so the prompt can be eyeballed without starting the
    # LLM. Run: python -m app.prompts
    demo = build_messages(
        "What is the median salary for a data scientist in Malaysia?",
        "[1] (source: seekers_ai_engineering_careers_2026.md, chunk 2, distance 0.27)\n"
        "Typical pay: median RM 9,200/month (based on 29 postings).",
    )
    for msg in demo:
        print(f"=== {msg['role'].upper()} ===")
        print(msg["content"])
        print()