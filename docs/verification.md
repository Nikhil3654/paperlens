# Scientific claim verification

## Goal

Verify a scientific claim against retrieved abstract sentences, returning a
verdict and traceable evidence. The first deliverable is a validated dataset
with recorded source hashes. No model score is claimed at this stage.

## Official data

Source: https://github.com/allenai/scifact

Download: https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz

The official release contains `corpus.jsonl`, `claims_train.jsonl`,
`claims_dev.jsonl`, and `claims_test.jsonl` under `data/`. The claims are
annotated with zero-based evidence sentence positions in the abstract.
Only `SUPPORT` and `CONTRADICT` are gold evidence labels. A claim with no
evidence annotation must **not** automatically be treated as a verified
`INSUFFICIENT` label. The official test split has no public verdict labels.

## Dataset setup

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.scifact --download
.\.venv\Scripts\python.exe -m pytest tests/test_scifact.py -q
```

On Kaggle use `python -m scripts.scifact --download` from the pinned Git
checkout. The downloaded corpus is in `data/scifact/`, ignored by Git. The
validation report is `reports/scifact_dataset.json`. It includes SHA-256
hashes to identify the dataset snapshot.

## Evaluation protocol

- Use the **training** claims for system development and calibration, with a
  reproducible train/calibration partition and a fixed seed.
- Freeze model choices and thresholds before looking at the final **dev**
  verdict results. Dev labels are public, but treat the split as the local
  held-out evaluation set and disclose any reuse.
- The official **test** claim labels are unavailable locally. Do not report
  SciFact test verdict accuracy without an authorized evaluation.
- Evaluate retrieval separately on a known query-to-document relevance set;
  the BEIR SciFact test collection is related to SciFact and is **not** an
  independent domain-transfer benchmark.
- Preserve evidence document IDs and sentence indices in every prediction.
- Later deliverables: deterministic BM25 baseline; oracle-evidence NLI
  baseline; retrieved-evidence NLI; context ablation; calibration; final
  reproducible comparison and a working PaperLens verification route.

## Dataset licensing

SciFact claims/annotations: CC BY 4.0. Corpus abstracts: ODC-By 1.0.
Retain attribution and review each license if redistributing data.
