# FinRAG Analyst

**Evidence-grounded financial research over SEC 10-K filings and Q4 earnings-call transcripts.**

[![CI](https://github.com/Maniyar07/FinRAG/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Maniyar07/FinRAG/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

FinRAG resolves company, fiscal year, and document scope *before* searching; combines dense vector search and BM25 keyword search with parent-child context; computes arithmetic in exact `Decimal` over validated fact IDs; and returns cited answers only when the indexed corpus supports them.

![FinRAG comparison table with synced inline citations and side-by-side SEC 10-K Evidence Inspector](docs/images/ui-evidence-inspector.png)

> **Disclaimer:** FinRAG is an offline-corpus document research system, not a live market-data service or investment adviser. Verify material conclusions against the cited filing or transcript.

---

## Interface Tour

| Research Desk (Empty State) | Live SSE Pipeline Stepper |
| --- | --- |
| ![FinRAG empty research desk with unified scope composer and starter prompts](docs/images/ui-empty-desk.png) | ![FinRAG live SSE streaming pipeline stepper with progress indicators](docs/images/ui-streaming-pipeline.jpg) |

- **Unified composer:** Company, fiscal year, and `All | 10-K | Call` scope controls live directly inside the auto-growing prompt dock.
- **Side-by-side verification:** Clicking any inline `[S#]` citation or source pill opens the resizable **Evidence Inspector** with the exact filing excerpt, section, and page metadata.
- **Paper Light & Graphite Dark:** Crisp CSP-safe vanilla HTML/CSS/JS frontend (`zero innerHTML`, zero external CDNs).

---

## Why Not a Basic Tutorial RAG?

| Failure Mode | Basic Tutorial RAG | FinRAG |
| --- | --- | --- |
| Cross-company / year bleed | Mixes MSFT 2024 & TSLA 2025 chunks | Deterministic scope locking *before* retrieval |
| Broken financial tables | Naive token slicing drops headers/units | Table-safe parent-child context + cell provenance |
| LLM arithmetic errors | Floating-point guesses in prose | Exact `Decimal` calculator over validated fact IDs |
| Fake or broken citations | Unchecked `[S1]` tags | Citation audit + explicit refusal on missing evidence |
| Reproducibility | Mutable vector store, ad-hoc tests | Immutable SHA-256 versioned indexes + green CI |

---

## Key Engineering Highlights

- **Scope before search:** Deterministic policy resolves company, fiscal year, document type, and locked comparison groups before retrieval — clarifying ambiguities or rejecting conflicting filters instead of silently guessing across companies.
- **Deterministic LangGraph tool routing:** Five strict Pydantic tools (`plan_financial_request`, `search_financial_documents`, `get_financial_statement`, `financial_calculator`, `finalize_financial_answer`) run under a Python router — routing itself makes zero LLM calls.
- **Exact financial math:** Calculations run with `Decimal` arithmetic exclusively over validated, source-bound fact IDs with unit, scale, period, and row/column provenance preserved.
- **Hybrid retrieval & lossless context:** Local Qdrant embeddings + BM25 lexical search fused via reciprocal-rank fusion (RRF), optional Cohere reranking (fails open to RRF), and extractive table-safe compression.
- **Immutable, reproducible indexes:** Each index version isolates Qdrant vectors, parent JSON chunks, lexical JSONL records, and a SHA-256 `manifest.json` validated at startup.
- **Defense-in-depth runtime:** Strict FastAPI contracts (`extra="forbid"`), CSP/security headers, zero-`innerHTML` vanilla JS frontend, trace allowlisting, concurrency admission, deadlines, cooperative cancellation, and single-flight TTL answer caching.

---

## Architecture

```mermaid
flowchart LR
    UI["Web UI / Streamlit / API"] --> API["FastAPI (backend/)"]
    API --> CS["ChatService"]
    CS --> Scope["Deterministic Scope Policy"]
    Scope -->|clarify / conflict / unavailable| API
    Scope -->|valid locked scope| Cache["Single-Flight Answer Cache"]
    Cache -->|miss| Graph["LangGraph Deterministic Router"]
    Graph --> Plan["plan_financial_request"]
    Graph --> Lookup["get_financial_statement"]
    Graph --> Search["Hybrid Search (Qdrant + BM25 + RRF + optional Cohere)"]
    Search --> Facts["Fact Extraction & Cell Validation"]
    Lookup --> Facts
    Facts --> Calc["Decimal Calculator (over fact IDs)"]
    Facts --> Final["Evidence Finalizer, Audit & Citations"]
    Calc --> Final
    Final --> API
```

For deeper diagrams and ingestion flow, see [finrag/README.md](finrag/README.md#architecture) and [docs/architecture-walkthrough.md](docs/architecture-walkthrough.md).

---

## Quick Start

Run commands from the `finrag/` directory (Python 3.11 or 3.12; verified on Python 3.12):

```powershell
cd finrag
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Add OPENAI_API_KEY and FINRAG_INDEX_VERSION=phase1-v2 to .env
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> (or run the Streamlit interface with `.\.venv\Scripts\python.exe -m streamlit run app.py`).

- **Restoring saved indexes:** Source PDFs/HTMLs are tracked under `finrag/Data/`; persisted indexes (default `phase1-v2`: MSFT/TSLA, 2024/2025, 10-K/transcript) are restored per [docs/handover-restore.md](docs/handover-restore.md).
- **Linux/macOS casing:** `src/config.py` and `fine_tuning/dataset_factory/cli.py` automatically fall back between `Data/` and `data/` on case-sensitive filesystems; see [finrag/README.md](finrag/README.md#quick-start) if you prefer a custom symlink layout.

### API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Readiness and loaded-index count |
| `GET` | `/api/catalogue` | Allowed indexes and corpus coverage |
| `POST` | `/api/chat` | Single grounded JSON response |
| `POST` | `/api/chat/stream` | SSE progress stages, heartbeats, and final result |
| `GET` | `/api/openapi.json` | OpenAPI 3 specification |

Full contracts: [docs/api.md](docs/api.md).

---

## Verification Status

Latest offline suite (**20 December 2026**, `main` with green GitHub Actions CI — see [CURRENT_STATE.md](CURRENT_STATE.md)):

- **759 passed**, **70 subtests passed**, **48 deprecation warnings** locally (**758 passed, 1 skipped** in clean CI snapshot without untracked local fine-tuning split).
- Historical RAGAS snapshots (30 / 60 / 90 questions): see [docs/evaluation-history.md](docs/evaluation-history.md).
- Run locally with:

```powershell
cd finrag
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:LANGSMITH_TRACING = "false"
$env:LANGCHAIN_TRACING_V2 = "false"
.\.venv\Scripts\python.exe -m pytest tests fine_tuning/dataset_factory/tests -q
```

---

## Documentation Map

| Topic | Document |
| --- | --- |
| Current implementation & boundaries | [CURRENT_STATE.md](CURRENT_STATE.md) |
| Full setup, ingestion & config reference | [finrag/README.md](finrag/README.md) |
| FastAPI HTTP & SSE reference | [docs/api.md](docs/api.md) |
| Observability & LangSmith tracing | [docs/observability.md](docs/observability.md) |
| Active vs legacy dependency map | [docs/architecture-dependencies.md](docs/architecture-dependencies.md) |
| End-to-end technical walkthrough | [docs/architecture-walkthrough.md](docs/architecture-walkthrough.md) |
| Handover & archive restoration | [docs/handover-restore.md](docs/handover-restore.md) |
| Proposed V2 design (not yet shipped) | [docs/rfc-v2-design.md](docs/rfc-v2-design.md) |
| Evaluation harness & RAGAS guide | [finrag/evals/README.md](finrag/evals/README.md) |
| Historical RAGAS benchmark snapshots | [docs/evaluation-history.md](docs/evaluation-history.md) |
| Separate QLoRA fine-tuning experiments | [finrag/fine_tuning/README.md](finrag/fine_tuning/README.md) |
| Contributor instructions | [AGENTS.md](AGENTS.md) |
| Historical dated reviews & repair logs | `docs/archive/` |

---

## Repository Layout

```text
FinRAG/
├── .github/workflows/ci.yml   Offline CI (pip check, ruff lint gate, compileall, pytest)
├── docs/                      API, architecture, observability, handover, RFC & archive/
├── pyproject.toml             Ruff lint/format config
├── LICENSE                    MIT License
├── finrag/
│   ├── backend/               FastAPI app, strict Pydantic contracts, lifecycle manager
│   ├── frontend/              Vanilla HTML/CSS/JS UI (zero innerHTML, strict CSP)
│   ├── src/                   agent/, app/, retrieval/, financial/, generation/, ingestion/
│   ├── evals/                 RAGAS harness, routing eval, gold builder & regression sets
│   ├── examples/              Runnable offline FastAPI learning demo
│   ├── fine_tuning/           Separate dataset factory, QLoRA trainer, tracking & reports
│   ├── scripts/               Manual live smoke script
│   ├── tests/                 Offline regression and API contract suite
│   ├── Data/                  Tracked source 10-K PDFs and transcript HTMLs (indexes gitignored)
│   ├── app.py                 Streamlit UI entry point
│   └── ingest_documents.py    Immutable index builder CLI
├── AGENTS.md
└── CURRENT_STATE.md
```

---

## Engineering Decisions

- **Why deterministic routing instead of free-form ReAct tool calling:** Scope resolution and tool transitions follow explicit Python policy so queries stay locked to validated companies, fiscal years, and document types with zero routing LLM calls.
- **Why `Decimal` over validated fact IDs:** Financial arithmetic refuses unverified LLM numbers and preserves unit, scale, period, and table row/column provenance from source documents.
- **Why modular vertical slices (`backend/`, `src/app/`, `src/agent/`, `src/generation/evidence/`):** Oversized orchestrators were split into focused modules (error mapping, trace sanitizing, scope validation, request execution, index loading, tool schemas, runtime state, evidence models/passages/scope checks) while keeping public module contracts and test patch points intact.
- **Why immutable versioned indexes:** Each corpus build writes Qdrant vectors, parent JSON records, lexical JSONL, and a SHA-256 `manifest.json` under an isolated index version so live indexes are never partially overwritten.

---

## License

Released under the [MIT License](LICENSE).
