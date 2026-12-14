"""Retrieval evaluation for MYJobLens.

Scores the retrieval half of the pipeline against a hand-built golden set,
with no LLM in the loop. This isolates "did the search find the right
chunk?" from "did the model write a good answer?" so a failure is always
attributable to one layer or the other.

Metrics
    source_hit@5    expected source file appears among the top-5 chunks
    answer@3        expected answer string appears among the top-3 chunks
    distance        cosine distance of the top hit (lower is closer)

Adversarial questions (refusal: true) have no expected answer, so they are
scored by llm_judge.py instead. Here they only report how far the closest
chunk landed, which indicates how off-topic the corpus is for them.

Run:  python eval/run_eval.py
Out:  eval/results/RESULTS.md  and  eval/results/retrieval_results.json
"""
from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retriever import get_collection, retrieve  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

GOLDEN = ROOT / "eval" / "golden_qa.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
TOP_K = 5
ANSWER_DEPTH = 3


def normalise(text: str) -> str:
    """Lowercase and strip whitespace so 'RM 9,200/month' matches 'rm 9,200 / month'."""
    return re.sub(r"\s+", " ", text.replace("\u2013", "-")).strip().lower()


def load_cases() -> list[dict]:
    cases = []
    with GOLDEN.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def main() -> int:
    if not GOLDEN.exists():
        print(f"Golden set not found: {GOLDEN}")
        return 1

    cases = load_cases()
    collection = get_collection()
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    scored = [c for c in cases if not c.get("refusal")]
    adversarial = [c for c in cases if c.get("refusal")]

    print(f"Loaded {len(cases)} cases "
          f"({len(scored)} answerable, {len(adversarial)} adversarial)\n")

    rows = []
    for case in scored:
        hits = retrieve(case["question"], top_k=TOP_K,
                        collection=collection, model=model)

        top_sources = [h["source"] for h in hits]
        source_hit = case["source"] in top_sources

        # The primary answer must appear in the top-3. Supporting tokens
        # ("answer_also") may sit deeper - the corpus splits them, e.g.
        # "OpenAI API" is in one chunk while "(17 postings)" is in another.
        # Requiring both in the top-3 would measure chunking, not retrieval.
        needle = normalise(case["answer"])
        joined = normalise(" ".join(h["text"] for h in hits[:ANSWER_DEPTH]))
        joined_all = normalise(" ".join(h["text"] for h in hits))
        answer_hit = needle in joined and all(
            normalise(t) in joined_all for t in case.get("answer_also", [])
        )

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected": case["answer"],
            "source_hit": source_hit,
            "answer_hit": answer_hit,
            "top_distance": hits[0]["distance"],
            "best_distance": min(h["distance"] for h in hits),
            "top_source": hits[0]["source"],
            "expected_source_rank": (
                top_sources.index(case["source"]) + 1 if source_hit else None
            ),
        })

    adversarial_rows = []
    for case in adversarial:
        hits = retrieve(case["question"], top_k=TOP_K,
                        collection=collection, model=model)
        adversarial_rows.append({
            "id": case["id"],
            "question": case["question"],
            "top_distance": hits[0]["distance"],
        })

    n = len(rows)
    source_rate = sum(r["source_hit"] for r in rows) / n
    answer_rate = sum(r["answer_hit"] for r in rows) / n
    med_dist = statistics.median(r["top_distance"] for r in rows)

    by_cat: dict[str, dict] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"n": 0, "src": 0, "ans": 0})
        c["n"] += 1
        c["src"] += r["source_hit"]
        c["ans"] += r["answer_hit"]

    # ---------- console ----------
    for r in rows:
        flags = []
        if not r["source_hit"]:
            flags.append("MISS-SOURCE")
        if not r["answer_hit"]:
            flags.append("MISS-ANSWER")
        mark = "ok  " if not flags else "FAIL"
        print(f"[{mark}] {r['id']} {r['category']:<10} "
              f"d={r['top_distance']:.3f} rank={r['expected_source_rank']} "
              f"{' '.join(flags)}")

    print()
    for r in adversarial_rows:
        print(f"[adv ] {r['id']} d={r['top_distance']:.3f} {r['question'][:58]}")

    print()
    print(f"source_hit@{TOP_K}   {source_rate:.3f}  ({sum(r['source_hit'] for r in rows)}/{n})")
    print(f"answer@{ANSWER_DEPTH}      {answer_rate:.3f}  ({sum(r['answer_hit'] for r in rows)}/{n})")
    print(f"median top distance {med_dist:.4f}")

    # ---------- write results ----------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "retrieval_results.json").write_text(
        json.dumps({
            "generated_by": "eval/run_eval.py",
            "source_hit_at": TOP_K,
            "answer_at": ANSWER_DEPTH,
            "source_hit_rate": round(source_rate, 4),
            "answer_rate": round(answer_rate, 4),
            "median_top_distance": round(med_dist, 4),
            "by_category": {
                k: {
                    "n": v["n"],
                    "source_hit_rate": round(v["src"] / v["n"], 4),
                    "answer_rate": round(v["ans"] / v["n"], 4),
                }
                for k, v in sorted(by_cat.items())
            },
            "rows": rows,
            "adversarial": adversarial_rows,
        }, indent=2),
        encoding="utf-8",
    )

    md = [
        "# Retrieval evaluation results",
        "",
        f"Generated by `eval/run_eval.py` against `eval/golden_qa.jsonl` "
        f"({n} answerable questions, {len(adversarial_rows)} adversarial).",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Source hit-rate @{TOP_K} | **{source_rate:.3f}** ({sum(r['source_hit'] for r in rows)}/{n}) |",
        f"| Answer presence @{ANSWER_DEPTH} | **{answer_rate:.3f}** ({sum(r['answer_hit'] for r in rows)}/{n}) |",
        f"| Median top-hit distance | {med_dist:.4f} |",
        "",
        "## By category",
        "",
        "| Category | n | Source hit-rate | Answer rate |",
        "|---|---|---|---|",
    ]
    for cat, v in sorted(by_cat.items()):
        md.append(
            f"| {cat} | {v['n']} | {v['src'] / v['n']:.3f} | {v['ans'] / v['n']:.3f} |"
        )

    misses = [r for r in rows if not (r["source_hit"] and r["answer_hit"])]
    md += ["", "## Misses", ""]
    if misses:
        md += ["| id | question | expected | source rank | top distance |",
               "|---|---|---|---|---|"]
        for r in misses:
            md.append(
                f"| {r['id']} | {r['question']} | {r['expected']} | "
                f"{r['expected_source_rank']} | {r['top_distance']:.3f} |"
            )
    else:
        md.append("None — every answerable question retrieved its source "
                  "and its answer.")

    (RESULTS_DIR / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS_DIR / 'RESULTS.md'}")

    return 0 if (source_rate >= 0.80 and answer_rate >= 0.90) else 1


if __name__ == "__main__":
    sys.exit(main())
