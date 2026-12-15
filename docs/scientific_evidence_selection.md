# Adaptive scientific evidence selection

This development experiment freezes the selected pretrained BGE-small and trained MiniLM-L12 BCE checkpoint (epoch 4). The CLI verifies the selection record, training data hashes, selected checkpoint hash, model revision and full internal validation scope before inference. It does not require the trained embedding checkpoint. It retrieves all chunks within the known paper, keeps top 40 candidates and separately scores depths 20 and 40 to reproduce the historical batching and ranking. Gold text is not passed to either model or policy. Raw relevance logits are not calibrated probabilities.

## Policies and evaluation

- Fixed top 1/3/5 chunks followed by paragraph deduplication, including the original top-3 baseline.
- Unique top 3/5 paragraphs.
- Absolute relevance threshold, and absolute threshold plus relative score gap (max 3/5 unique paragraphs).
- Expansion: if fewer than two paragraphs pass the combined threshold/gap at depth 20, consider depth 40 if it contains additional candidates. An empty result means no selected textual evidence, not that the question is unanswerable.

The fixed grid uses logit thresholds -6,-4,-2,0,2,4,6 and gaps 1,2,4. Five paper-disjoint folds (seed 42) select policies on four folds and evaluate them on the remaining fold. The primary objective is unchanged macro Evidence F1, subject to no decrease in textual-gold F1 and at most 0.02 absolute recall loss on calibration papers relative to the fixed top-3 baseline. These constraints are **not guaranteed on the audit folds**. The fixed baseline is always eligible. Report overall F1, textual-gold-only F1, textual recall/hit rate, empty rate, textual-gold empty rate, number of passages and expansion rate. Empty-empty scores follow the existing evidence scorer and must not be interpreted as answerability. The final fit policy is chosen using all internal papers after cross-validation; its fit metrics are not out-of-fold metrics. The original reranker was already selected on these papers, so even the grouped policy audit is not independent held-out evaluation. No official dev/test evaluation is performed.

## Run

```bash
python -m scripts.calibrate_scientific_evidence --data /path/to/data --reranker-run /path/to/l12_bce_best --selection docs/scientific_retrieval_selection.json --device cuda --output reports/scientific_evidence_run
```

Use a fresh output path. Review `summary.json` (baseline parity, out-of-fold comparison, final fitted rule and grid), `out_of_fold_questions.json`, and `ranked_evidence.jsonl` (question, ranked chunk text, source paragraph IDs, section metadata, raw logits, and initial retrieval position). No new weights are written. Both depths are scored offline, so expansion rate is an estimate of how often deeper reranking would be requested, not a live latency measurement. Keep raw text artifacts privately; do not commit generated outputs. If parity fails or out-of-fold results do not support a better policy, retain fixed top-3 until further investigation. Do not treat score thresholds as calibrated answer confidence or apply them to another model without validation.
