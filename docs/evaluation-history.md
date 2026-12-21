# Evaluation History & Benchmark Snapshots

> [!NOTE]
> All numbers below are **historical snapshots** recorded on earlier index/code revisions. They are preserved for transparency and comparison — do not present them as fresh scores for the current `main` / `ui-redesign` code without re-running `finrag/evals/evaluate_ragas.py`.

---

## Summary of Recorded Runs

| Snapshot / Local Artifact | Scope | Answered | Scope Match | Faithfulness | Context Precision | Context Recall | Relevancy | Factual Correctness | Aggregate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ragas_results_phase1_v1_full_old.json` | 30 q (`phase1-v1`) | 30 / 30 (100%) | 100.0% | 0.9315 | 0.8709 | 0.9250 | 0.7518 | 0.5973 | — |
| `ragas_results.json` | 60 q (`ragas_gold.json`) | 59 / 60 (98.3%) | 96.7% | 0.8702 | 0.7787 | 0.9195 | 0.8042 | 0.6816 | **0.8108** |
| `ragas_cleaned_full.json` | 60 q (`ragas_gold.json`) | 59 / 60 (98.3%) | 96.7% | 0.9532 | 0.7934 | 0.9322 | 0.8005 | 0.6281 | **0.8215** |
| `ragas_cleaned_full_run2.json` | 60 q (`ragas_gold.json`) | 59 / 60 (98.3%) | 96.7% | 0.9015 | 0.7694 | 0.9322 | 0.7988 | 0.6854 | **0.8175** |
| `ragas_full_recheck.json` | 60 q (`ragas_gold.json`) | 59 / 60 (98.3%) | 96.7% | 0.8952 | 0.7994 | 0.9266 | 0.8025 | 0.6817 | **0.8211** |
| `production_90_full.json` ([review](archive/evals/PRODUCTION_90_REVIEW_2026_10_28.md)) | 90 q (`ragas_gold_90.json`, `phase1-v2-repair-20261024`) | 67 / 90 (74.4%) | 98.9% | 0.8808 | 0.8710 | 0.9577 | 0.7629 | 0.7806 | **0.8506** |

### Key takeaways from the history

- **Retrieval recall stayed consistently strong (`0.92–0.96`)** across the 30-, 60-, and 90-question suites.
- **Faithfulness (`0.87–0.95`)** remained high because FinRAG enforces inline `[S#]` citation grounding and refuses to guess when evidence is missing.
- **90-question production review (28 Oct 2026):** On the 67 answered questions, aggregate RAGAS reached **0.8506** with **0 invalid citation IDs** across 103 citation entries; the remaining 23 questions were `insufficient_evidence` (19), `plan_validation_failed` (3), and `provider_error` (1).
- Detailed dated engineering reviews live in `docs/archive/evals/`.

---

## Standard Format for Future Runs

To keep future experiments structured (e.g., comparing **Dense vs. Hybrid vs. Hybrid + Rerank**), save every run with a dated filename under `finrag/evals/results/`:

```powershell
cd finrag
.\.venv\Scripts\python.exe -m evals.evaluate_ragas `
  --dataset evals/ragas_gold_90.json `
  --output evals/results/2026-12-21_phase1-v2_hybrid.json
```

And append one row to the table above with the exact date, index version, retrieval mode, answered count, and the 5 RAGAS means.
