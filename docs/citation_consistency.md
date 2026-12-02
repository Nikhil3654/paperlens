# Citation consistency experiment

This is the single, predeclared next experiment after the failed evidence-acceptance threshold search. It uses the **unchanged top-1 SciFact training baseline**, and no new retrieval or sentence-ranking models.

## Question

For an accepted evidence document, does the same NLI model assign the same verdict when given **only the three sentences PaperLens cites** rather than the full abstract? Would abstaining when these verdicts disagree improve official evidence-grounded scores?

This is an internal self-consistency test, **not independent fact-checking**, a calibrated probability, or proof that a citation entails the claim. The full-abstract NLI may also truncate long abstracts.

## Method

1. Validate the complete, saved 809-claim train run, dataset hashes, and citation offsets.
2. Reconstruct the exact rank-one baseline from the original result files.
3. For each rank-one positive prediction, run DeBERTa on `(cited sentence text, claim)`; the same model is used for both NLI passes. **Never provide gold annotations at inference.**
4. Compare two predeclared policies using the unmodified official AI2 SciFact evaluator:
   - `top1`: preserve the originally predicted rank-one evidence.
   - `agreement`: preserve rank-one evidence only if the citation-only NLI verdict equals the original document-level SUPPORT or CONTRADICT verdict; otherwise return no evidence for that claim.
5. Report both official scores, disagreement types, annotated versus unannotated document diagnostics, model/evaluator revisions, and a row-level citation review CSV. The latter uses gold labels **only after inference**, for error analysis.

The consistency rule can only **remove** predictions; it cannot recover missing rank-one predictions, find new documents, or change verdict labels or sentence IDs.

## Decision rule (before running)

Use `agreement` only if **abstract rationalized F1 strictly improves**, **sentence+label F1 does not decrease**, and **abstract rationalized recall remains at least 90% of top1**. Otherwise keep `top1`, report the negative finding and move on. This is a development decision based on previously explored training data, not a held-out performance claim.

## Run on Kaggle

With the original `pipeline_train/results.jsonl`, `predictions.jsonl`, `summary.json`, SciFact data, the repository checked out to the new commit, and the pinned official evaluator:

```bash
python -m scripts.citation_consistency \
  --data data/scifact \
  --run /kaggle/working/reports/pipeline_train \
  --evaluator /kaggle/working/scifact-evaluator/evaluator/eval.py \
  --output /kaggle/working/reports/citation_consistency \
  --batch-size 8
```

Output: `summary.json`, `citation_reviews.csv`, both official metric JSON files, and the complete `top1_predictions.jsonl` and `agreement_predictions.jsonl`. Models may download on first use; the test is optimized to avoid running BGE retrieval or cross-encoder ranking again.

A future change must integrate the **chosen** rule into `src/claim_verifier.py`, recompute overall verdicts, and freeze settings before evaluating 300 held-out SciFact dev claims. The present patch is a standalone controlled experiment, **not product policy deployment**.
