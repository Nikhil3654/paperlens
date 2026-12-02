# PaperLens scientific claim verification pipeline

## Objective

Run one **end-to-end** claim through the existing SciFact abstract corpus without giving the system gold documents or gold sentence positions. The pipeline reuses the measured BGE-small retriever, DeBERTa NLI model with full-abstract context, and MiniLM cross-encoder sentence ranker. It is a research prototype, not a trusted scientific fact checker.

## Architecture

1. Retrieve ranked scientific abstracts using `scripts.retrieval.dense_rankings` (cached corpus embeddings).
2. For the top three nonempty abstracts, predict SUPPORT, CONTRADICT, or INSUFFICIENT with `src.verification.NliVerifier`.
3. For document predictions of SUPPORT or CONTRADICT, rank that document's original abstract sentences using `src.evidence_ranking.score_ranking` and the existing MiniLM cross-encoder.
4. Return the predicted per-document label, cited sentence indices and verbatim source text; aggregate SUPPORT + CONTRADICT into `CONFLICTING`.
5. Export a complete `predictions.jsonl` in the original SciFact evaluator schema and a detailed, human-readable `results.jsonl`. Both are generated **without inspecting gold evidence**.

## Run

From the repository root in Kaggle (GPU recommended, Internet required for first model download):

```bash
python -m scripts.scifact --download
python -m scripts.claim_verifier --data data/scifact --split train --limit 5 --output reports/pipeline_smoke
python -m scripts.claim_verifier --data data/scifact --claim 'Higher doses reduce symptoms in adults.' --output reports/claim_demo
```

When smoke tests pass, run the full training split, including claims without annotations:

```bash
python -m scripts.claim_verifier --data data/scifact --split train --output reports/pipeline_train
```

All model dependencies are taken from the PaperLens project; offline tests do not download checkpoints:

```bash
python -m pytest tests/test_claim_verifier.py -v
```

The output directory contains:

- `results.jsonl`: all claims, aggregate verdicts, per-document labels, retrieved titles, selected sentence indices, verbatim citations, and raw **uncalibrated** NLI scores.
- `predictions.jsonl`: one record per claim, with `id` and `evidence` mapping document IDs to SUPPORT/CONTRADICT labels and sentence offsets; empty mappings are permitted.
- `summary.json`: exact dataset SHA-256 hashes, Git commit, configuration, model details, and observed aggregate verdict counts. **No accuracy metric is claimed at this step.**

Use `--sentence-ranker lexical` to test the pipeline without loading the cross-encoder. The production candidate remains `cross_encoder` because the training-set evidence-ranking study favored it. This fallback is **not** a separately tuned configuration.

## Known limitations / milestone boundary

- The NLI model reads complete abstract strings but may truncate long inputs at its token limit. Record and measure this before the held-out evaluation.
- NLI softmax outputs have **not been calibrated**. Do not display them as probabilities of scientific truth.
- A retrieved, highly ranked sentence does **not** necessarily justify the abstract-level verdict. Citation–verdict consistency checks come after the first end-to-end evaluation.
- `INSUFFICIENT` means this model did not produce a positive verdict among the checked documents; it does not prove no evidence exists in the literature. `CONFLICTING` means competing *model predictions*, not confirmed scientific controversy.
- The original SciFact annotations are absent from inference. `claims_train.jsonl` may still contain annotations for evaluation, but `verify_claims` ignores them entirely.
- This stage uses SciFact abstracts rather than arbitrary user-uploaded PDFs. Keep those validation claims separate.
- The official SciFact evaluation (`allenai/scifact-evaluator`) must be run in the next milestone, with a baseline ablation using the identical split and corpus. Freeze configuration before evaluating the 300 development claims.

## Acceptance checks

- Both a single previously unseen claim and all train claims produce JSONL output.
- Every non-neutral citation resolves to a real source document and original zero-based abstract sentence index.
- No gold document IDs, labels, rationale offsets, or cited IDs influence inference.
- The official prediction file has one record per submitted claim, including an empty evidence dictionary for claims without predicted evidence.
- No new branch, model fine-tuning, or extra agent component is needed.
