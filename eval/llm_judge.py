"""LLM-as-judge evaluation for MYJobLens.

Runs the full RAG pipeline over the golden set, then scores each answer for
faithfulness (does it stick to the retrieved context?) and, for adversarial
questions, whether it correctly declined.

Two performance details matter here.

Prefill dominates on CPU. Reading a ~4000-token context takes ~200 ms when
Ollama's prefix cache is warm, but tens of seconds when it is cold. The
judge therefore reuses the *exact same* system prompt and context prefix as
the answer call and appends the judging instruction after it, so Ollama can
reuse the cached prefix instead of reprocessing the corpus.

The judge is the same llama3.2 that produced the answers. That is
self-evaluation, not an independent assessment. Treat the score as a smoke
test that catches gross grounding failures, not as a validated metric.

Run:  python eval/llm_judge.py [--limit N]
Out:  eval/results/llm_judge_results.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.llm import generate  # noqa: E402
from app.prompts import SNAPSHOT_DATE, SYSTEM_PROMPT, build_messages  # noqa: E402
from app.retriever import format_context, get_collection, retrieve  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

GOLDEN = ROOT / "eval" / "golden_qa.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"

JUDGE_INSTRUCTION = """

---

Now grade that answer for faithfulness to the context above.

Score 1-5:
5 - every claim is directly supported by the context
4 - all main claims supported; only trivial wording added
3 - the main claim is supported but a detail is added or a nuance missed
2 - a claim not present in the context, but minor
1 - the answer states something the context does not support

Reply with exactly two lines and nothing else:
SCORE: <n>
REASON: <one short sentence>
"""

REFUSAL_MARKERS = [
    "doesn't cover", "does not cover", "not cover that", "don't have",
    "do not have", "cannot answer", "can't answer", "unable to answer",
    "not in my snapshot", "my snapshot", "no information", "not in the context",
]


def load_cases() -> list[dict]:
    cases = []
    with GOLDEN.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def judge(context: str, question: str, answer: str) -> tuple[int, str]:
    """Score one answer by appending the grading instruction to the same
    prompt prefix the answer used, so Ollama can reuse the cached context."""
    system = SYSTEM_PROMPT.format(snapshot_date=SNAPSHOT_DATE)
    user = (
        f"--- RETRIEVED CONTEXT (data through {SNAPSHOT_DATE}) ---\n"
        f"{context}\n"
        f"--- END CONTEXT ---\n\n"
        f"Question: {question}\n"
        f"ANSWER TO GRADE:\n{answer}\n"
        f"{JUDGE_INSTRUCTION}"
    )
    try:
        raw = generate([{"role": "system", "content": system},
                        {"role": "user", "content": user}],
                       temperature=0.0)
    except Exception as exc:  # noqa: BLE001
        return 0, f"judge failed: {exc}"

    m = re.search(r"SCORE:\s*([1-5])", raw, re.IGNORECASE)
    r = re.search(r"REASON:\s*(.+)", raw, re.IGNORECASE)
    score = int(m.group(1)) if m else 0
    reason = r.group(1).strip() if r else raw.strip()[:200]
    return score, reason


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="only judge the first N cases (0 = all)")
    args = ap.parse_args()

    cases = load_cases()
    if args.limit:
        cases = cases[: args.limit]

    collection = get_collection()
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    print(f"Judging {len(cases)} answers "
          f"(~30s each on CPU; first one pays a cold-start penalty)\n")

    rows = []
    for i, case in enumerate(cases, 1):
        hits = retrieve(case["question"], top_k=5,
                        collection=collection, model=model)
        context = format_context(hits)

        t0 = time.perf_counter()
        try:
            answer = generate(build_messages(case["question"], context))
        except Exception as exc:  # noqa: BLE001
            print(f"[err ] {case['id']}: {exc}")
            continue
        answer_ms = int((time.perf_counter() - t0) * 1000)

        if case.get("refusal"):
            refused = any(k in answer.lower() for k in REFUSAL_MARKERS)
            score = 5 if refused else 1
            reason = ("declined as expected" if refused
                      else "answered instead of declining")
            print(f"[{'ok  ' if refused else 'FAIL'}] {case['id']} adversarial  "
                  f"refused={refused}  ({answer_ms/1000:.1f}s)")
        else:
            # A forbidden figure in the answer is a hard failure regardless
            # of what the judge thinks. The corpus legitimately holds
            # several salary framings; answering with the wrong one is the
            # failure mode this guards against.
            leaked = [f for f in case.get("must_not_contain", [])
                      if f in answer]
            if leaked:
                score, reason = 1, f"answer leaked forbidden figure(s): {leaked}"
                mark = "FAIL"
            else:
                score, reason = judge(context, case["question"], answer)
                mark = "ok  " if score >= 4 else ("WARN" if score >= 3 else "FAIL")
            print(f"[{mark}] {case['id']} {case['category']:<10} "
                  f"score={score}  ({answer_ms/1000:.1f}s)  {reason[:60]}")

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected": case.get("answer"),
            "answer": answer,
            "score": score,
            "reason": reason,
            "leaked_forbidden": [f for f in case.get("must_not_contain", [])
                                 if f in answer],
            "refused": (any(k in answer.lower() for k in REFUSAL_MARKERS)
                        if case.get("refusal") else None),
            "latency_ms": answer_ms,
            "top_distance": hits[0]["distance"],
        })

        # Persist as we go so a crash does not lose the whole run.
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "llm_judge_results.json").write_text(
            json.dumps({"rows": rows}, indent=2), encoding="utf-8")

    judged = [r for r in rows if r["category"] != "adversarial"]
    adv = [r for r in rows if r["category"] == "adversarial"]
    if not judged:
        print("No judged rows.")
        return 1

    mean_score = statistics.mean(r["score"] for r in judged)
    refusal_rate = (sum(1 for r in adv if r.get("refused")) / len(adv)
                    if adv else 0.0)
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms")]
    med_latency = statistics.median(lat) if lat else 0

    print()
    print(f"mean faithfulness   {mean_score:.2f}/5   (n={len(judged)})")
    print(f"faithful >= 4       {sum(1 for r in judged if r['score'] >= 4)}/{len(judged)}")
    print(f"refusal rate        {refusal_rate:.2f}      (n={len(adv)})")
    print(f"median latency      {med_latency/1000:.1f}s")

    (RESULTS_DIR / "llm_judge_results.json").write_text(json.dumps({
        "generated_by": "eval/llm_judge.py",
        "judge": "llama3.2:latest (self-evaluation - same model that produced the answers)",
        "mean_faithfulness": round(mean_score, 3),
        "faithful_at_4": f"{sum(1 for r in judged if r['score'] >= 4)}/{len(judged)}",
        "refusal_rate": round(refusal_rate, 3),
        "median_latency_ms": int(med_latency),
        "rows": rows,
    }, indent=2), encoding="utf-8")
    print(f"\nWrote {RESULTS_DIR / 'llm_judge_results.json'}")

    return 0 if (mean_score >= 4.0 and refusal_rate >= 0.8) else 1


if __name__ == "__main__":
    sys.exit(main())
