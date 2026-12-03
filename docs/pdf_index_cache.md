# Sample PDF index cache

The PDF QA demo previously re-extracted, chunked and re-embedded all five PDFs at every server startup. The service now caches the original chunk list, normalized BGE embedding matrix, and FAISS index in `data/cache/pdf_index/`.

Each immutable cache key includes source file SHA-256 hashes, source titles and order, model name, embedding revision field, and chunker settings. The manifest contains hashes of the stored artifacts. A missing, invalid or corrupted entry is regenerated; the index must match the chunk count and embedding dimensions. Files are staged under the same cache root before publishing. **Do not load or share untrusted FAISS cache artifacts.**

This is a first caching step, not incremental PDF ingestion. It still computes input file hashes and loads the query embedding model and MiniLM reranker at startup. Search latency may therefore stay near the measured 2.5 seconds; this change principally avoids repeated PDF extraction and corpus encoding. A changed PDF triggers full sample-corpus regeneration; incremental per-document ingestion comes in the following library milestone.

The sample PDF embedding model is still loaded by its floating model identifier. Until we pin the PDF-QA model revision, the cache's revision field is `unlocked`, so a behind-the-scenes model-weight update is not detectable. Treat this as a development cache, not a reproducibility guarantee. The SciFact verifier's separate pinned model lock and benchmark are not changed by this patch.

Run `python -m pytest tests/test_pdf_index_cache.py -v`; then run `python -m pytest tests/ -q`. Restart FastAPI and inspect `GET /api/health`: `index_cache_hit` should be `false` on a clean first startup and `true` after restarting with unchanged PDFs. The cache is generated in `data/cache/pdf_index/`. The cache files are generated and must not be committed.
