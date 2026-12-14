🇲🇾 **MYJobLens** — Malaysian Job Insights RAG Chatbot

Ask anything about Malaysian jobs: salary, demand, skills, sector trends.
Every answer is grounded in a cited source, or the bot says it doesn't know.

[![status](https://img.shields.io/badge/status-working%20%E2%9C%85-2c0a718-blue)](https://github.com/ry-hann/myjoblens)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## What it is

A Retrieval-Augmented Generation chatbot that answers questions about the
Malaysian job market using a curated, openly-cited snapshot of public
sources — with every factual claim traceable back to the specific chunk it
came from.

```
🇲🇾 MYJobLens                                     [Ready]
                                                   Ollama: llama3.2:latest
  What is the median salary for a data             Corpus: 10 chunks
  scientist in Malaysia?                           Snapshot: 15-Oct-2026

  You:  What is the median salary for a data
        scientist in Malaysia?

  Bot:  The median salary for a data scientist in Malaysia is
        RM 9,200/month [3].

        ▸ Sources used
          [3] seekers_ai_engineering_careers_2026.md (chunk 2, distance 0.27)
              "The pay jump is large (roughly RM 4,200 → RM 9,200 at the
               median)..."
```

## What it is NOT

- ❌ **Not live.** Answers reflect a snapshot dated **15-Oct-2026**. The UI says so.
- ❌ **No live scraping** of LinkedIn / JobStreet / Indeed — their ToS prohibit it and their bot protection blocks it within minutes.
- ❌ **No paid APIs.** Every tool is free and local. Cost per query: **RM 0.00**.
- ❌ **Not a career coach.** It reports what the sources say about the market, not what you should do.

---

## Results

Measured on a hand-built golden set of **30 questions** (25 answerable, 5 adversarial).
Reproduce with `python eval/run_eval.py`.

### Retrieval (no LLM in the loop)

| Metric | Value | Target |
|---|---|---|
| Source hit-rate @ 5 | **1.000** (25/25) | ≥ 0.80 |
| Answer presence @ 3 | **1.000** (25/25) | ≥ 0.90 |
| Median top-hit distance | 0.227 | < 0.35 |

### End-to-end (LLM-as-judge)

| Metric | Value | Target |
|---|---|---|
| Mean faithfulness | *see `eval/results/`* | ≥ 4.0 / 5 |
| Refusal rate on out-of-scope questions | *see `eval/results/`* | ≥ 0.80 |
| Median latency (cold context) | ~66 s at `top_k=4` | — |
| Cost per query | RM 0.00 | RM 0.00 |

> **Caveat on the judge:** the same `llama3.2` that produced the answers also
> scores them. That is self-evaluation, not an independent assessment — treat
> it as a smoke test that catches gross grounding failures, not a validated
> metric. The retrieval numbers above are the ones with no such caveat.

### On latency

Prefill dominates on CPU. The model has to read the whole retrieved context
before it can generate a token, so latency scales with context size, not with
answer length:

| top_k | Context | Cold latency | Answer correct? |
|---|---|---|---|
| 3 | ~9,200 chars | ~47 s | yes |
| **4** (default) | **~12,600 chars** | **~66 s** | **yes** |
| 5 | ~16,000 chars | ~87 s | yes |

Measured on this machine (8 CPU threads, `llama3.2` Q4_K_M, no GPU), with
Ollama's prefix cache deliberately bypassed so every call paid a full prefill.
**These are cold numbers.** Repeating an identical question with the same
retrieved context hits the prefix cache and returns in ~6 s, but real traffic
rarely repeats a question verbatim, so the cold figure is the one to plan
against.

`top_k=4` is the default because the retrieval evaluation measures answer
presence at depth 3 as 1.000 — extra chunks buy latency, not accuracy. The
bigger lever is chunk size: halving the chunk size halves the context and
therefore roughly halves the wait.

### By question category

| Category | n | Source hit-rate | Answer rate |
|---|---|---|---|
| Fact recall | 8 | 1.000 | 1.000 |
| Skill demand | 6 | 1.000 | 1.000 |
| Numerics | 6 | 1.000 | 1.000 |
| Comparison | 5 | 1.000 | 1.000 |
| Adversarial (refusal) | 5 | — | scored by judge |

---

## Architecture

```
data/raw/*.html
     │  ingestion/parse.py      trafilatura + html2text
     ▼
data/chunks/*.md
     │  ingestion/embed.py      BGE-small-en-v1.5 → 384-dim vectors
     ▼
data/chroma/                    ChromaDB, persistent, gitignored
     │  app/retriever.py        query → top-k nearest chunks (cosine, HNSW)
     ▼
app/prompts.py                  system rules + numbered [1]..[k] context block
     │  app/llm.py              Ollama HTTP client (temperature 0.1)
     ▼
app/api.py                      FastAPI: POST /query, GET /health
     │  app/ui.py               Streamlit chat interface
     ▼
Browser
```

**Why `ingestion/` and `app/` are separate:** ingestion runs once per corpus
change; `app/` runs on every user request. Conflating them would mean a
deployed instance re-parses HTML on every cold start.

**Why each file is its own module** — ask of any file: *how many distinct
reasons does it have to change?*

| File | One job | Changes when |
|---|---|---|
| `ingestion/parse.py` | HTML → clean Markdown | Parser library changes |
| `ingestion/embed.py` | Markdown → vectors → ChromaDB | Chunk size or model changes |
| `app/retriever.py` | Question → relevant chunks | Corpus schema or model changes |
| `app/prompts.py` | The system prompt only | Prompt wording changes |
| `app/llm.py` | Talks to the LLM provider | You swap Ollama for a cloud API |
| `app/api.py` | HTTP contract, JSON, status codes | The API surface changes |
| `app/ui.py` | Browser-facing chat | The interface changes |

---

## The prompt does the heavy lifting

`app/prompts.py` enforces six rules. Each exists because its absence causes
a specific, observed failure:

| Rule | Enforces | Breaks without it |
|---|---|---|
| 1. Grounding | Only facts present in the context | Invented salary figures |
| 2. Citation | End each claim with `[1]`, `[2]` | Vague "according to reports" |
| 3. Unsupported questions | Say so plainly; answer partial questions partially | Confident nonsense on out-of-scope questions |
| 4. Precision | State units and framing; never convert monthly to yearly | RM 9,200/month silently becoming RM 110,400/year |
| 5. Language | Answer in Bahasa Melayu if asked in Bahasa Melayu | English answer to a BM question |
| 6. No advice | Report the market, do not coach the user | Unsolicited career plans |

**Retrieved context is placed in the *user* message, not the system message.**
Retrieved web text is untrusted content — if it contains something that looks
like an instruction, it must not be treated as one.

---

## Stack

| Layer | Tool | Why |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (33M params, 384-dim) | Free, local, fast on CPU |
| Vector store | ChromaDB (HNSW, cosine space) | Embedded, zero-server, persists to disk |
| LLM | Ollama + `llama3.2:latest` (3B) | Free, local, no API key, no per-token cost |
| Backend | FastAPI + uvicorn | Async, typed, auto-generated OpenAPI docs |
| Frontend | Streamlit | ~150 lines of Python for a real chat UI |
| Deploy | Hugging Face Spaces (free CPU tier) | Public URL, no credit card |

---

## Reproduce

### Prerequisites

| Requirement | Version | Check with |
|---|---|---|
| Python | 3.10+ | `python --version` |
| Git | any recent | `git --version` |
| Ollama | 0.3+ | `ollama --version` |
| Llama 3.2 | 3B (2.0 GB) | `ollama list` |

### 1. Clone and install

```bash
git clone https://github.com/ry-hann/myjoblens.git
cd myjoblens

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate           # macOS / Linux

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Start Ollama and pull the model

```bash
ollama serve                          # or launch the Ollama desktop app
ollama pull llama3.2:latest
ollama list                           # confirm the model is present
```

### 3. Build the corpus

The corpus is committed as clean Markdown; the vector index is regenerated
locally because it's a build output.

```bash
python ingestion\parse.py       # HTML  → data/chunks/*.md
python ingestion\embed.py       # .md   → data/chroma/  (10 vectors)
python -m app.search_test       # verify retrieval still works
```

### 4. Run the services

Two processes. The UI talks to the API over HTTP, so it exercises the same
code path that gets deployed.

```bash
# Terminal 1 — the API
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

# Terminal 2 — the UI
streamlit run app\ui.py
```

Open **http://localhost:8501**.

### 5. Verify

```bash
curl.exe -s http://127.0.0.1:8000/health
```

```json
{"status":"ok","ollama_available":true,"ollama_model":"llama3.2:latest",
 "corpus_chunks":10,"snapshot_date":"15-Oct-2026","error":null}
```

> Write the POST body to a file rather than inline — PowerShell mangles
> escaped quotes inside a `curl -d` argument.

```bash
'{"question": "What is the median salary for a data scientist in Malaysia?"}' \
  | Set-Content -Path query.json -Encoding UTF8
curl.exe -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" -d "@query.json"
```

---

## Evaluation

```bash
python eval\run_eval.py      # retrieval: hit-rate, answer presence, distance
python eval\llm_judge.py     # end-to-end: faithfulness, refusal rate, latency
```

| File | Purpose |
|---|---|
| `eval/golden_qa.jsonl` | 30 questions with expected answers and sources |
| `eval/run_eval.py` | Scores retrieval with no LLM in the loop |
| `eval/llm_judge.py` | Scores faithfulness and refusal behaviour |
| `eval/results/` | Generated output — `RESULTS.md`, JSON |

**Why retrieval is tested separately:** if the final answer is wrong, at least
one of four layers is at fault — parsing, chunking, retrieval, or prompting.
Testing retrieval in isolation means a wrong answer is *attributable*.
Distance alone isn't sufficient — a chunk about "ethics, policy and project
management" scored 0.227 on a salary question while containing no salary
figure at all. That's why the eval asserts both a distance ceiling **and**
answer presence.

### The regression guard worth having

The corpus legitimately contains two different salary framings for data
scientists: **RM 9,200/month** (a median from Seekers.my) and
**RM 90,000/year** (an average from BusinessPlusAI). Both are correct; they
answer different questions. A model reading the wrong chunk answers the
monthly-median question with the annual figure — a plausible, confident,
wrong answer.

The golden set encodes that as `must_not_contain`:

```json
{"id": "F01", "question": "What is the median monthly salary for a data
 scientist in Malaysia?", "answer": "RM 9,200/month",
 "must_not_contain": ["90,000", "240,000"]}
```

`llm_judge.py` treats a leaked figure as a hard failure regardless of what
the judge thinks. This turned a bug found during development into a
permanent guard — and it is the kind of check that distinguishes a real
evaluation from a green checkmark.

---

## Corpus

| # | Source | Type | Used for |
|---|---|---|---|
| 02 | Seekers.my — AI Engineering Careers in Malaysia 2026 | HTML | Role-by-role salary medians; skill demand by posting frequency |
| 03 | BusinessPlusAI — AI Jobs Market in Malaysia 2026 | HTML | Annual salary bands; hot roles; talent-gap figures |
| 01 | DOSM Salaries and Wages Statistics | PDF | Reserved — authoritative government source |
| 08 | Anonymised Malaysian job-postings dataset | CSV | Reserved — tabular salary-by-role statistics |

Full inventory with rationale and dates: [`data/raw/SOURCES.md`](data/raw/SOURCES.md).

**Snapshot:** 15-Oct-2026 · 10 chunks from 2 articles (28 KB of clean text from 299 KB of raw HTML).

**The corpus contains a genuine disagreement.** Seekers.my reports a median of
RM 9,200/month for data scientists; BusinessPlusAI reports RM 144K–240K per
year for senior data scientists in tech. Both are correct with different
framings. The prompt tells the bot to present both rather than silently pick
one — and never to convert a monthly figure into a yearly one.

---

## Known limitations

- **The corpus is thin.** 10 chunks cover salary medians, skill demand,
  sector trends and talent gaps — not every question anyone might ask.
- **Adversarial scoring is weak.** The refusal metric counts string
  markers, so a bot that said "my snapshot doesn't cover that" for *every*
  question would score 5/5. The judge is the only real check here.
- **The judge grades itself.** Same model, same corpus.
- **Substring matching.** `"9,200"` would also match `"19,200"`.
- **No CI.** The eval runs manually.
- **English-first.** Bahasa Melayu answers translate English facts; the
  corpus is almost entirely English.

---

## Project layout

```
myjoblens/
├── app/
│   ├── api.py           FastAPI: POST /query, GET /health
│   ├── llm.py           Ollama client: health_check(), generate()
│   ├── prompts.py       System prompt + build_messages()
│   ├── retriever.py     retrieve(), format_context()
│   ├── search_test.py   Retrieval smoke test
│   └── ui.py            Streamlit chat interface
├── data/
│   ├── raw/             Source HTML + SOURCES.md
│   ├── chunks/          Cleaned Markdown
│   └── chroma/          Vector index (gitignored, regenerable)
├── eval/
│   ├── golden_qa.jsonl  30-question golden set
│   ├── run_eval.py      Retrieval evaluation
│   ├── llm_judge.py     Faithfulness / refusal evaluation
│   └── results/         Generated results
├── ingestion/
│   ├── parse.py         HTML → Markdown
│   └── embed.py         Markdown → vectors
├── requirements.txt
└── README.md
```

---

## License

MIT
