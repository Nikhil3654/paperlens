# PaperLens reliability integration

The **winning training-set policy is retrieval-rank-one evidence only**. Inspect
up to three retrieved documents with NLI; only keep a SUPPORT or CONTRADICT
prediction if it came from *retrieval rank 1*. A positive rank-2 or rank-3
prediction must **not** be promoted when rank 1 is neutral. Inference never
reads gold evidence annotations. This exactly matches the post-hoc top1
ablation used by the official SciFact benchmark.

Do not enable citation-agreement filtering in production; that experiment did
not satisfy our predeclared rationale-F1 and recall decision rule. Its outputs
remain useful as diagnostics, not independent evidence of correctness.

## Local checks

```bash
python -m pytest tests/test_claim_verifier.py tests/test_reliability.py -q
```

## Kaggle

1. Check out a clean, pushed Git SHA on the existing `verification` branch.
2. Install `requirements.txt` if present and `requirements-verification.txt`.
3. Run `python -m scripts.scifact --download` if `data/scifact` is missing.
4. Resolve the model revisions **once**, before final evaluation, and commit
   the resulting `model_revisions.json` to the same branch:

```bash
python -m scripts.model_versions --output model_revisions.json
```

5. With that file available, run a short train smoke test, then a full train
   run to confirm top1 reproduces the official baseline (training abstract
   rationalized F1 ~0.5189; sentence+label F1 ~0.3067). Because pinned
   revisions may differ from earlier, these values must be **measured**, not
   assumed. Confirm metadata says `models_locked: true` and
   `evidence_policy: top1`. Only then freeze the commit and evaluate dev.

```bash
python -m scripts.claim_verifier --data data/scifact --split train \
  --limit 5 --model-lock model_revisions.json \
  --output reports/reliability_smoke
python -m scripts.claim_verifier --data data/scifact --split train \
  --model-lock model_revisions.json \
  --output reports/reliability_train
```

Use the **same pinned model revisions, corpus and evaluator** for the final
300-claim SciFact dev benchmark, with no tuning after inspecting dev scores.

Note: SciFact evaluates abstract-level verification. These results do not
validate arbitrary full-length PDF scientific claims. NLI scores are
uncalibrated and citation text does not guarantee semantic faithfulness.
