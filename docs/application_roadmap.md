# PaperLens application roadmap

## Scope and research boundary

Ship a local research workspace with persistent full-text retrieval, user PDF import, QASPER research Q&A and SciFact claim verification. Keep the SciFact benchmark frozen at `af50e73` (300 development claims: 41.99% abstract+rationale F1; 23.81% sentence+label F1). These are prototype scores, not a guarantee of scientific correctness. The Q&A and verification collections have distinct evidence formats and benchmark protocols. No paid APIs or hosting. Continue on `application` and merge once the release gates pass.

## Ordered milestones

| Milestone | Deliverable | Completion gate |
| --- | --- | --- |
| Baseline | Existing API contract and successful repeat-query timings | Four all/scoped semantic/hybrid cases pass; citation IDs and scope checked; preserve old test suite |
| Library | Stable document and chunk IDs; SQLite metadata; local embedding cache; FAISS exact index; bounded scope cache | Reopening unchanged library invokes no document encoding; changed/new documents alone encoded; invalid cache rejected; citations resolve after restart |
| PDF import | Local file import, then bounded multipart upload; explicit import state and errors | New PDF searchable; duplicate import no new chunks; corrupt/blank PDF fails safely; no path traversal; old library remains usable on failure |
| QASPER | Pinned official release, section/paragraph evidence IDs; train-only 50-paper pilot, then full collection | Counts and hashes validated; no question/answer annotations in index; restart works; build time, storage and memory recorded |
| Q&A evaluation | Existing extractive pipeline compared with BM25, dense, hybrid and reranker ablations | Paper-scoped official answer and evidence F1; separate collection-wide retrieval metric; freeze before test; unanswerable metrics and limitations reported |
| Interface | Library, Q&A and claim verification tabs | New import can be searched; citations inspectable; API failures distinct from abstention; SciFact corpus label and uncalibrated scores visible |
| Release | Runtime dependencies, reproducible notebook, docs, CI and demo | Clean checkout setup works, all tests pass, benchmark tag retained, warm latency and cold startup measured; known limitations documented |

## Architecture contract

- SQLite stores source IDs, source type, hashes, titles, source locators and import state. Use stable versioned chunk IDs derived from source identity, text/version and location. PDFs retain page numbers; QASPER retains section and paragraph IDs; SciFact retains abstract sentence IDs.
- Store embeddings with model revision, chunker version, parameters, normalization, ordered IDs and checksums. Validate shape and row alignment. Cache only locally generated/trusted artifacts; no arbitrary uploaded indexes or pickle files. Start with exact FAISS, not distributed vector infrastructure.
- Import writes staging artifacts and publishes a consistent library generation atomically; failed imports leave the old generation available. Serialize writes and invalidate affected scope caches. Rebuild cheap index structures from cached vectors when needed; avoid re-embedding unchanged documents.
- Maintain separate collections and explicit provenance. Don't claim cross-paper synthesis or full-PDF verification is validated by SciFact. Keep old routes compatible as new routes are introduced.
- Run heavy corpus encoding on Kaggle using pinned revisions; import verified artifacts only. Keep raw data, private documents and generated indexes out of Git. Record dataset and dependency versions, commit SHA and license notices.
- Don't add arXiv live discovery, agents, OCR, or new models until core release criteria pass. Scanned PDFs can be rejected with a clear explanation initially.

## Baseline procedure

Run `python -m scripts.application_baseline --repeats 5` against the existing server. Restart the server from the same committed checkout; record the server startup duration separately. The script checks structural citation consistency and scoped retrieval and records the first encounter and repeated successful request times separately. A five-repeat p95 is descriptive only; use at least 30 repeats per case for the final latency report. Do not count failed requests as successful latency. The baseline is not an answer-quality benchmark.

## Sources

- QASPER paper: https://aclanthology.org/2021.naacl-main.365/
- Dataset: https://huggingface.co/datasets/allenai/qasper
- Official evaluator: https://github.com/allenai/qasper-led-baseline
- FAISS serialization: https://github.com/facebookresearch/faiss/wiki/Index-IO%2C-cloning-and-hyper-parameter-tuning
