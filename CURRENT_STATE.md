# FinRAG current state

Reviewed: **6 November 2026**. Application source baseline: **`35b8584`** on
`langgraph-experiment`. This documentation refresh does not change application
code. Update this page when the implementation changes.

## Start here

The outer `FinRAG/` directory is the Git root; `finrag/` contains the application.
The checkout can have another name, such as `FinRAG_Phase1_Corrected`.

| Need | Read |
| --- | --- |
| Contributor and Codex instructions | [AGENTS.md](AGENTS.md) |
| Setup, configuration, architecture, and commands | [Application README](finrag/README.md) |
| Restore saved artifacts or update an existing clone | [docs/handover-restore.md](docs/handover-restore.md) |
| Presentation and component walkthrough | [docs/architecture-walkthrough.md](docs/architecture-walkthrough.md) |
| Active and legacy dependencies | [docs/architecture-dependencies.md](docs/architecture-dependencies.md) |
| HTTP contracts | [docs/api.md](docs/api.md) |
| Traces and usage diagnostics | [docs/observability.md](docs/observability.md) |
| Evaluation datasets and execution | [Evaluation README](finrag/evals/README.md) |
| Dataset preparation, training, and tracking | [Fine-tuning README](finrag/fine_tuning/README.md), [training](finrag/fine_tuning/training/README.md), [tracking](finrag/fine_tuning/tracking/README.md) |
| Proposed Version 2 work and status | [Version 2 design](docs/rfc-v2-design.md) |

Use current code and tests to resolve discrepancies. Dated repair notes and saved
evaluation reports are evidence for their stated snapshots. They are not a
current backlog or a guarantee about a later deployment.

## Implemented request path

1. FastAPI (`finrag/backend/main.py`) validates public requests and manages one
   `ChatService` per allowed index. Streamlit (`finrag/app.py`) uses the same
   application service. Startup checks manifests and stored record counts.
2. `src/app/chat_service.py` resolves company, filing year, document type, locked
   comparison groups, and pending clarifications. Optional semantic parsing cannot
   bypass the index catalogue. Complete validated answers can be reused from a
   bounded in-memory cache.
3. Uncached searchable requests enter `src/agent/graph.py`. A deterministic router
   selects tools within an action budget; routing itself makes no model call.
4. `src/agent/tools.py` exposes `plan_financial_request`,
   `search_financial_documents`, `get_financial_statement`, `financial_calculator`,
   and `finalize_financial_answer`. Model-assisted planning is validated before
   evidence tools can run.
5. Structured numeric/table lookup uses stored parent evidence. When that cannot
   satisfy the request, scoped dense and BM25 search, rank fusion, optional Cohere
   reranking, and budgeted parent context supply evidence. Facts must pass source,
   period, row/column, unit, and request-binding checks.
6. The calculator uses validated fact IDs. The finalizer uses
   `src/generation/evidence_answer.py` for evidence selection, deterministic numeric
   rendering, synthesis, narrative quote audits, and request coverage. Bounded
   recovery can search missing requirements without widening scope.
7. `ChatService` adapts the result and checks citations/output contracts. The API
   returns decisions, sources, request IDs, safe diagnostics, and usage metadata.
   Answers can be complete, explicitly partial, or withheld when validation fails.

Paths beginning with `src/` are relative to `finrag/`. See the source for exact
branch conditions; neither every request nor every tool needs every stage.

## What is implemented, and what remains proposed

| Area | Current implementation | Remaining boundary |
| --- | --- | --- |
| Runtime | LangGraph, deterministic routing, scoped tools, evidence/fact validation, calculator, citations, bounded recovery and caching | Formula-catalog-driven multi-step execution is not wired into the graph |
| Providers | OpenAI embeddings; chat factory supports a separate OpenAI-compatible URL/key and evidence-model selection | No complete role-aware provider/capability framework or automatic adapter loading |
| Fine-tuning | Dataset construction, review/splits, QLoRA trainer, training notebook, recorded reports, and backed-up adapter files | An available adapter is not proof of compatibility with the active finalization schema or approval for each model role |
| Tracking | Separate MLflow importer for reviewed historical training, quality, and serving summaries | Historical lineage is explicitly partial; this is not live MLflow instrumentation of every training run |
| Model serving | Endpoint benchmark tools and configurable compatible chat endpoints | No integrated Ollama packaging, model lifecycle, or readiness workflow |
| Runtime controls | Strict API contracts, scope/tool restrictions, security headers, trace sanitation, provider timeouts/retries, concurrency admission, request deadlines, cooperative cancellation, optional LangSmith tracing | No authentication/authorization or per-user isolation; no complete PII redaction/injection-detection enforcement layer |

`AnswerGenerator` and `answer_fact_validator.py` are retained, separately tested
legacy utilities. The active finalization path uses `evidence_answer.py`, financial
fact validation, and `answer_guardrails.py`. Structured lookup is active; it is
used by both agent tools and financial fact handling.

## Local configuration and restored data

- `.env` belongs at `finrag/.env`, next to `requirements.txt`. Recreate it from
  `.env.example`; real credentials are intentionally absent from Git and releases.
- Standard setup creates `finrag/.venv`. An existing outer `.venv` also works when
  commands use its interpreter. `AGENTS.md` shows how to detect both locations.
  Recreate virtual environments on a new machine instead of moving an old one.
- The default example selects `phase1-v2`, `text-embedding-3-small`, and 1,536
  dimensions. Embedding settings must match the selected manifest. The default
  chat model is `gpt-4o-mini`; a saved QLoRA adapter is not enabled automatically.
- Source documents are tracked. Saved indexes, adapter/tokenizer files, experiment
  work/MLflow data, gold-builder work, and additional evaluation results are in the
  five archives linked by `docs/handover-restore.md`. Extract them into the repository root.
- `phase1-v2` covers MSFT/TSLA, 2024/2025, 10-K/transcript. Read the selected index
  manifest and `/api/catalogue` for the actual restored coverage/counts. Other
  index versions can exist locally and are not implied by a plain clone.
- Keep the original ZIPs and checksum file as backups. `git pull` updates tracked
  source/documents; it does not download new release archives or recreate `.env`.
- The runtime uses lowercase `data/`, while the Windows-origin archives use
  `Data/`. On Linux/macOS case-sensitive filesystems, follow the symlink guidance
  in the application README before starting the server.
- Historical MLflow artifact URIs can contain old-machine paths. Use the separate
  restore/import instructions in `docs/handover-restore.md` to view summaries on a new machine.

## Verification record

Last recorded full offline `pytest` run: **6 November 2026**, application source `35b8584`:

- `tests` plus `fine_tuning/dataset_factory/tests`: **759 passed**,
  **70 subtests passed**, **49 dependency deprecation warnings**.
- Python syntax: 155 tracked Python files; JSON parsing: 26 JSON files and one
  notebook. `pip check`: no broken requirements.
- External network connections and tracing were disabled for that run; localhost
  test traffic was allowed. The sandbox run hit Windows temporary-folder access
  errors; the rerun outside the sandbox passed with the same network restrictions.

Phase 1–2 portfolio cleanup, P0/P1 bug fixes, and modular splits (S1–S5): **20 December 2026** (on `langgraph-experiment`):

- `backend/` split into `errors.py`, `trace_sanitizer.py`, `scope_validation.py`, `request_runner.py`, and thin `main.py` (`f0030f9`).
- `src/app/` extracted `query_logger.py`, `agent_trace_adapter.py`, and `index_loader.py` from `chat_service.py` (`edbd531`).
- `src/agent/` extracted `tool_schemas.py` and `runtime_state.py` from `tools.py` (`5011393`).
- `src/generation/evidence/` extracted `models.py`, `text_passages.py`, and `scope_checks.py` from `evidence_answer.py` while keeping all 4 test-patched symbols on `evidence_answer.py`.
- Added MIT `LICENSE`, automatic `Data/` / `data/` fallback resolution in `src/config.py` and `fine_tuning/dataset_factory/cli.py`, sorted imports (`I001`) in `backend/models.py`, `backend/service_manager.py`, and `src/app/answer_cache.py`, and added scoped `ruff check` (run from repo root against `pyproject.toml`) + `examples scripts` byte-compilation to `.github/workflows/ci.yml`.
- `tests` plus `fine_tuning/dataset_factory/tests` (with `pytest==9.1.1` from `finrag/requirements-dev.txt`, tracing disabled): **759 passed**, **70 subtests passed**, **48 deprecation warnings** in **11.69s**.
- `compileall` and `pip check`: exit 0 with no broken requirements.
- `ruff check --config pyproject.toml` on all refactored modules (`finrag/backend`, `finrag/src/app`, `finrag/src/agent/tool_schemas.py`, `finrag/src/agent/runtime_state.py`, `finrag/src/agent/tools.py`, `finrag/src/generation/evidence`, `finrag/src/generation/evidence_answer.py`): **0 errors**.
- Markdown relative-link check across 37 tracked `.md` files: **0 broken links**.
- Limits: `node` is not installed locally to run `node --check` on `frontend/app.js`; no provider-backed live evaluation, RAGAS scoring, or training benchmark was run.

Frontend UI/UX redesign (`ui-redesign` branch after `580f55b`): **20 December 2026**:

- Rebuilt `finrag/frontend/index.html`, `styles.css`, and `app.js` with Editorial Paper (Light) + Graphite (Dark) design tokens, semantic `10-K`/`Call`/`Calc` accents, slim collapsible history-only rail, unified auto-growing composer with integrated scope controls and sliding segmented pill, dynamic catalogue-driven coverage matrix, live SSE pipeline stepper with elapsed timer, Executive Memo report layout with `Copy CSV`/`Copy Markdown`, on-demand resizable right-hand Evidence Inspector (mobile bottom sheet), `Ctrl+K` command palette, `/` focus shortcut, and top-center non-overlapping toasts — preserving strict CSP (`style-src 'self'; script-src 'self'`), zero `.innerHTML`, localStorage keys, and FastAPI/SSE contracts.
- Verification: `pytest tests fine_tuning/dataset_factory/tests -q` passed **759 passed, 48 warnings, 70 subtests passed** (including `test_fastapi.py` static/CSP/security checks); static check confirmed 0 duplicate/missing DOM IDs, 0 missing `elements.*`/`state.*` properties, 0 sub-12px font sizes, 0 inline styles/scripts, 0 `.innerHTML`, and balanced CSS/JS brackets.
- Limits: `node` is not installed locally and no live browser MCP was connected in this session; visually inspect Light/Dark, sidebar collapse, multi-line typing, streaming, Evidence Inspector drag-resize, and mobile layout before merging `ui-redesign` into `main`.

These results describe the source and environment tested here. A new PC still
needs its own dependency/configuration checks and a startup/query check. No fresh
provider-backed quality evaluation, RAGAS scoring, training, or inference benchmark
was performed for this documentation refresh. Do not combine scores from older
reports into a new current-quality claim.

## Next work

Choose improvements from an observed failure or an explicitly requested feature.
Keep financial grounding, request contracts, and immutable index compatibility
covered by relevant regression checks. Version 2 work needs explicit acceptance
criteria for provider roles, training/output-schema compatibility, model serving,
lineage, and security controls. Update this page and the affected guides as those
features are actually delivered.
