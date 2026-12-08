# QASPER model comparison

Four sequential experiments on the original 50-paper, 122-question training pilot. No production code or index is modified. A control rerun uses the canonical MiniLM model ID and newly resolved model revisions; compare the control with the previous 0.192721 F1@3 before interpreting gains. Exact matching, text-only evidence scoring and paper scope are unchanged. No QASPER fine-tuning, held-out metrics or Answer F1 is claimed. The runner records immutable model revisions, package versions, GPU, preparation time and per-question scores. Reuse `revisions.json` to repeat a run. Scoped indexes are prepared outside request timing. GPU and Windows timings are not directly comparable.

From the repository root after installing its existing dependencies and `requirements-qasper.txt`:

```
python -m scripts.qasper_pilot import --limit 50
python -m scripts.compare_qasper_models --device cuda --max-questions 30 --output reports/qasper_model_smoke
python -m scripts.compare_qasper_models --device cuda --max-questions 0 --revisions reports/qasper_model_smoke/revisions.json --output reports/qasper_model_comparison
```

Use `--device cpu` for local execution. Kaggle GPU is recommended for the larger reranker. The original persistent index is not required; the runner constructs experiment-specific indexes in memory. The exact pilot corpus hash is checked before running. Do not upload generated PDF libraries, tokens or annotation files. Compare F1@3, Recall@5, Recall@20, hit rate and latency against the new control on the same hardware. Keep a separate, unseen dataset split for final validation.
