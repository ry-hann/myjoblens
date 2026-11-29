"""Smoke test for app/retriever.py — checks retrieval quality without an LLM.

Each case pairs a question with (a) a maximum acceptable cosine distance
for the top hit and (b) the expected answer string. Both must pass: the
distance proves the topic is close, the answer string proves the answer was
actually retrieved. Distance alone can pass while the retrieved chunk is
merely on-topic.

Run:
    python -m app.search_test
"""
from __future__ import annotations

import sys

from sentence_transformers import SentenceTransformer

from .retriever import EMBED_MODEL_NAME, get_collection, retrieve

# (label, question, max acceptable top-hit distance, expected answer string)
# distance = 1 - cosine_similarity, so LOWER is closer.
# ~0.5 = clearly related, ~0.9 = unrelated.
# The answer string must appear in one of the top-k chunks. Distance alone
# only proves the topic is close - it does NOT prove the answer was found.
CASES = [
    ("median data scientist salary",
     "What is the median monthly salary for a data scientist in Malaysia?",
     0.5, "9,200"),
    ("most-requested pipeline tool",
     "Which data pipeline tool appears most often in Malaysian job postings?",
     0.5, "Kafka"),
    ("AI talent gap by 2030",
     "How many AI professionals does Malaysia need by 2030?",
     0.6, "30,000"),
]

def main() -> int:
    collection = get_collection()
    print(f"{collection.count()} chunks in corpus ({EMBED_MODEL_NAME})\n")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    failures = []
    for label, question, ceiling, answer in CASES:
        hits = retrieve(question, top_k=3, collection=collection, model=model)
        top = hits[0]
        ok = top["distance"] < ceiling
        joined = " ".join(h["text"] for h in hits)
        found = answer in joined
        print(f"[{'ok  ' if ok else 'FAIL'}] {label}: "
              f"{top['source']} chunk {top['chunk_idx']} "
              f"d={top['distance']} (ceiling {ceiling})")
        print(f"       answer '{answer}': "
              f"{'FOUND' if found else 'NOT FOUND'} in top-{len(hits)}")


        print(f"       {top['text'][:160].rstrip()}...")
        print()
        if not ok or not found:
            failures.append(label)

    if failures:
        print(f"{len(failures)}/{len(CASES)} failed: {', '.join(failures)}")
        return 1
    print(f"all {len(CASES)} queries retrieved, answers present")
    return 0

if __name__ == "__main__":
    sys.exit(main())