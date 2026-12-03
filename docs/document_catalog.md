# Persistent document catalog — first stage

The PDF index cache stores extracted text, embeddings and FAISS index. The new SQLite catalog in `data/library/metadata.sqlite` stores **source metadata and citation locations** for the same indexed PDFs. It is synchronized only *after* the existing search index loads or builds successfully.

The sample catalog is keyed by source path. A document keeps its ID through restarts and changes in file contents. Each row tracks filename, title, SHA-256, source type, readable page count and chunk count. The `chunk_locations` table maps original chunk IDs to document IDs and page numbers. This is needed before implementing additional documents without breaking citations.

The catalog sync validates that every chunk maps unambiguously to a known sample PDF and that chunk IDs and citation positions are valid. Updates use one SQLite transaction; a failed update cannot partially replace existing metadata. Catalog creation neither triggers embedding work nor changes semantic/hybrid search results. Existing uploaded/dataset metadata will not be deleted by sample sync.

Check with:

```powershell
.\.venv\Scripts\python.exe -c "from src.document_catalog import catalog_summary; print(catalog_summary())"
```

Expected after running FastAPI on the original sample set: `{'ready': True, 'document_count': 5, 'page_count': 119, 'chunk_count': 382}` (if corpus unchanged).

**Scope:** This commit does **not** implement user PDF uploads, duplicate-content rejection or incremental FAISS updates. These follow after the catalog is stable and tested. The first sample sync currently relies on unique `(title, filename)` values from the existing PDF reader; later ingestion will assign document IDs directly to chunks to handle repeated filenames. Ignore `data/library/` in Git; do not commit the SQLite database.
