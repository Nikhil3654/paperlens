# QASPER 50-paper pilot

A separate, reproducible training split collection to evaluate full-text research retrieval. This pilot **does not** modify `/api/search`, the five original PDFs, user-uploaded PDFs, or the frozen SciFact claim verifier. Browser/API integration follows after verifying this CLI pipeline.

## Verified data source

- **Dataset:** `allenai/qasper` (<https://huggingface.co/datasets/allenai/qasper>), CC BY 4.0.
- **Split:** `train` only; 888 training papers, 50 chosen deterministically by paper ID.
- **Revision:** `91bc63e221475d59a6e17e4299fbfc5a919d7c7a` (override with `--revision`).
- **Content:** structured abstract, sections and paragraphs. **No QASPER `qas`, questions, answers, or gold evidence are saved in the retrieval corpus.**
- **Citations:** section name and 1-based paragraph index, with stable paper/paragraph/chunk IDs. The system does not fabricate PDF page numbers.

## Setup and commands (PowerShell, repository root)

```powershell
.\.venv\Scripts\python.exe -m pip install "datasets>=3,<5"

# Download a pinned QASPER training split and prepare 50 papers.
.\.venv\Scripts\python.exe -m scripts.qasper_pilot import --limit 50

# Review paper IDs and counts before embedding.
.\.venv\Scripts\python.exe -m scripts.qasper_pilot status

# Reuse existing BGE-small model to embed QASPER paragraphs and save FAISS index.
.\.venv\Scripts\python.exe -m scripts.qasper_pilot build

# Run again to confirm index_cache_hit=true; no re-embedding on cache hit.
.\.venv\Scripts\python.exe -m scripts.qasper_pilot build

# Section/paragraph citation search (not yet end-to-end QA).
.\.venv\Scripts\python.exe -m scripts.qasper_pilot search --query "How are transformer models evaluated?" --mode hybrid

# For official paper-scoped QA, select the ID from `status`:
.\.venv\Scripts\python.exe -m scripts.qasper_pilot search --query "What evaluation metrics were used?" --paper-id "EXACT_QASPER_ID" --rerank
```

To import a previously downloaded, trusted QASPER JSON or JSONL file instead of connecting to Hugging Face, use `import --source C:\path\to\qasper-train.json --limit 50`. The source file must contain the official QASPER paper schema.

## Safety, correctness and limits

- Files are written under `data/qasper/pilot/` and must **not** be committed; the manifest records corpus hashes and counts. A clean checkout reproduces the corpus by rerunning import/build.
- A cache hit reuses stored normalized vectors and the local FAISS index. Only load FAISS artifacts you generated and control locally.
- Dense retrieval is BGE-small; hybrid combines dense FAISS and BM25 using RRF; `--rerank` adds the existing MiniLM cross-encoder.
- The existing five-PDF `/api/search` endpoint is intentionally unchanged; QASPER search is a separate CLI pilot for now.
- This pilot reports **retrieved evidence, not generated or officially scored answers**. Training-split experiments cannot be described as held-out validation scores. The validation and test splits remain reserved for later controlled evaluation.
- QASPER has figures and tables represented by `FLOAT SELECTED` markers. This pilot indexes structured text paragraphs; complex tables and figures are not fully reconstructed.
