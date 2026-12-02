# PaperLens scientific verification API

This API exposes the **frozen SciFact abstract verifier**. It is a research prototype,
not general verification of uploaded PDFs and not a guarantee of scientific truth.
Held-out scores: **41.99%** abstract+rationale F1 and **23.81%** sentence+label F1.

## Setup

1. Use the `application` Git branch, which includes the merged `verification` work.
2. Install `requirements.txt` and `requirements-verification.txt` into the same environment.
3. Provide `data/scifact/corpus.jsonl` from the official SciFact archive. The file is not committed.
4. Provide `model_revisions.json` generated in the verification stage. Do not substitute moving model revisions.
5. Start the existing backend: `python -m uvicorn api.main:app --reload`.
   The existing application also initializes its PDF demonstration index at startup;
   ensure its sample PDF dependencies/data are available.

Environment overrides (optional):

- `PAPERLENS_SCIFACT_DIR`: directory containing `corpus.jsonl` (default `data/scifact`)
- `PAPERLENS_MODEL_LOCK`: pinned model lock (default `model_revisions.json`)
- `PAPERLENS_RETRIEVAL_CACHE`: cache for corpus vectors (default `artifacts/retrieval`)

No models are downloaded when importing the API or visiting `/api/verify/status`.
The first verification request loads the three **pinned** models and SciFact embeddings.
They stay loaded for subsequent requests in the same process. Each worker process
has its own model copies, so use a single worker on memory-limited machines.

## Endpoints

`GET /api/verify/status` — returns corpus configuration and model-loaded flags.

`POST /api/verify` — accepts a 3–1,000-character scientific claim:

```json
{"claim": "Treatment reduces symptoms."}
```

Example **structure** (not an actual model response):

```json
{
  "claim": "Treatment reduces symptoms.",
  "verdict": "SUPPORT",
  "documents_checked": 3,
  "sources": [{
    "doc_id": 123, "title": "Scientific paper", "retrieval_rank": 1,
    "verdict": "SUPPORT", "nli_score_uncalibrated": 0.8,
    "nli_probabilities": {"entailment": 0.8, "neutral": 0.1, "contradiction": 0.1},
    "sentence_ids": [1],
    "evidence": [{"sentence_id": 1, "text": "The original evidence sentence."}]
  }],
  "interpretation": "Model predictions for the searched corpus; not established scientific truth.",
  "corpus": "SciFact scientific abstracts",
  "scores_calibrated": false
}
```

The inference policy is the benchmarked `top1`: inspect three retrieved documents,
but accept evidence **only from retrieval rank 1** if its NLI label is SUPPORT or CONTRADICT.
A positive document at rank 2 is never promoted. No gold evidence is used at inference.

- `422`: blank/invalid/oversized claim.
- `503`: corpus or model lock missing, or model dependencies unavailable.
- Model scores are **uncalibrated**; do not display them as certainty.
- An insufficient verdict means the chosen model/corpus failed to establish support;
  it does not prove the claim is false.

Offline tests: `python -m pytest tests/test_verification_api.py -q`.
