# PaperLens — Frozen SciFact Verification Benchmark

## Executive summary

The PaperLens scientific claim-verification pipeline was frozen before evaluation and scored against the official SciFact development annotations. The held-out evaluation covers **300 claims** over a corpus of **5,183 scientific abstracts**. **No project-side fitting or threshold changes were performed on these held-out claims.** The dev results are weaker than the training-split evaluation, particularly on evidence-grounded metrics. This is a research prototype, not a scientifically validated fact-checking authority.

## Reproducibility

- **Git commit:** `af50e73152ee4c4005adc219a13495645ae085a8`
- **Dataset:** SciFact official release, `dev` split (300 claims); report records a non-partial run
- **Corpus SHA-256:** `b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62`
- **Development claims SHA-256:** `86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217`
- **Retrieval:** `BAAI/bge-small-en-v1.5`, top 3 candidates fetched, **rank-one-only positive evidence acceptance**
- **Verification:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, full abstract
- **Evidence ranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, top 3 cited sentences
- **Accelerator:** `cuda`
- **Python / PyTorch:** `3.13.16` / `2.11.0+cu130`
- **Reported full-run runtime:** `50.174` seconds for the batch of 300 claims; **this is not a measured online p95 response latency**
- **Model revisions:**
  - `BGE-small embedding model`: `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
  - `DeBERTa-v3 NLI`: `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`
  - `MiniLM cross-encoder`: `233902d25c440f23af6f7d6e94d2946bac0bee0a`

The included `official_dev.json` contains precision, recall and F1 produced by the evaluation run. The evaluator's Git SHA is **not embedded in this attached report**; it should be recorded separately from the original Kaggle scoring environment. All source-model checksums and inference commit are captured in the pipeline summary.

## Official evaluation scores

| Metric | Training-split checkpoint | Held-out dev | Difference |
|---|---:|---:|---:|
| Abstract label F1 | 57.06% | 48.82% | -8.24 percentage points |
| Abstract + rationale F1 | 51.84% | 41.99% | -9.85 percentage points |
| Sentence selection F1 | 34.66% | 30.61% | -4.05 percentage points |
| Sentence + label F1 | 30.64% | 23.81% | -6.83 percentage points |

**Full held-out dev precision and recall:**

| Metric | Precision | Recall | F1 |
|---|---:|---:|---:|
| Abstract label F1 | 54.07% | 44.50% | 48.82% |
| Abstract + rationale F1 | 46.51% | 38.28% | 41.99% |
| Sentence selection F1 | 26.16% | 36.89% | 30.61% |
| Sentence + label F1 | 20.35% | 28.69% | 23.81% |

## Prediction and integrity audit

- **Claims exported:** 300 unique claims, in consistent order across `results.jsonl` and `predictions.jsonl`.
- **Model verdict distribution:** SUPPORT 110, CONTRADICT 62, INSUFFICIENT 128; no CONFLICTING outputs because the accepted evidence policy is rank-one-only.
- **Positive evidence documents output:** 172; all other claims have empty evidence maps.
- **Document sources per result:** at most one; all accepted sources are retrieval rank one.
- **Citation budget:** exactly 3 cited sentences per positive prediction in this run (516 sentence predictions total).
- **Evidence provenance:** each predicted citation ID aligns with the detailed source excerpt IDs; validity against corpus text was not independently checked from this archive because it did not contain the raw corpus.
- **Abstract-level document+verdict true positives inferred from official P/R:** 93; **document+verdict+complete-rationale true positives:** 80. These are official annotation matches, not guarantees of scientific truth.
- **Evidence-free reference claims:** Do not equate missing SciFact annotations with proven insufficient evidence; reference incompleteness can penalize legitimate evidence.

## Interpretation

The development evaluation shows a tangible generalization gap: abstract+rationale F1 falls from 51.84% on the training-split checkpoint to 41.99% on dev, while sentence+label F1 falls from 30.64% to 23.81%. We should retain and publish these results without retuning on the development set. The gold test labels are unavailable in this workflow.

**Limitations:** Predicted NLI class probabilities are not calibrated; source-level citation consistency is not guaranteed; full abstract input may be truncated; accepted predictions originate only from the first retrieval-ranked document; disagreements across multiple studies cannot be robustly resolved under this policy; held-out data may overlap pretraining of third-party pretrained models. The current benchmark evaluates SciFact abstracts, **not arbitrary full-length PDFs**.

## Merge and next product phase

Merge the complete verification research branch into `main` once local tests and checks pass, preserving this report and evaluation files. Create a new long-lived branch named `application` from the updated `main`. The next product phase should (1) integrate the pipeline into the existing FastAPI and frontend workflows, (2) expose citation and uncertainty limitations honestly, (3) provide a reproducible Kaggle run, (4) test user workflows, and (5) publish documentation and demo. **Do not optimize against held-out development scores after inspecting them.**
