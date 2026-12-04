# Incremental research PDF imports — first version

This stage adds an **authenticated API** for importing text-based PDFs into the existing FastAPI research library, without re-embedding the five original papers. Uploaded files are stored under SHA-256 names in `data/library/uploads/`, limited to 15 MB / 200 pages, and registered in the existing SQLite document catalog. Duplicate file contents (including duplicates of sample papers) return 409. Scanned and encrypted PDFs are rejected. Original names are only used as human-readable titles and cannot select filesystem paths.

## Local use

In the **server terminal** (PowerShell), configure a secret before starting the server:

```powershell
$env:PAPERLENS_ENABLE_UPLOADS = '1'
$env:PAPERLENS_UPLOAD_TOKEN = .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
Write-Host "Upload token: $env:PAPERLENS_UPLOAD_TOKEN"
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In another PowerShell window, use the printed token (do **not** commit or screenshot the token):

```powershell
$token = Read-Host "Paste the upload token"
curl.exe -X POST http://127.0.0.1:8000/api/library/upload -H "X-PaperLens-Upload-Token: $token" -F "file=@C:\path\to\new_paper.pdf"
Invoke-RestMethod http://127.0.0.1:8000/api/library
Invoke-RestMethod http://127.0.0.1:8000/api/papers
```

Import is API-only for now; the web upload control comes in a later frontend step. Do **not** enable uploads in a public deployment without additional access controls, rate limiting, quotas, and a secure way to manage secrets. The token authenticates the upload endpoint, but the existing library/search endpoints have no multi-user privacy isolation; use locally or on a private server.

## How indexing works

- The sample five-paper corpus continues to use its existing full-corpus on-disk index cache.
- Every uploaded document has an **independent** content-addressed embedding cache, so importing a new PDF does not run embedding inference for old papers.
- The in-memory FAISS index and BM25 index are rebuilt from **already computed** vectors and chunks when the corpus changes. This is not a fully online FAISS-index update, but avoids expensive re-embedding.
- After restart, the service reloads cached sample vectors and per-PDF cached vectors, preserving the document catalog, search sources and evidence mapping. Filter-specific index caches are invalidated on import.
- The ingest operation builds and validates its new combined state before swapping it in; invalid PDFs do not alter the searchable collection.
- Files are not committed to Git; keep `/data/library/` and `/data/cache/` ignored.

## Tests and limitations

Run `python -m pytest tests/test_custom_pdf_import.py -v` and the full test suite. After importing, compare paper and chunk counts, then restart FastAPI and confirm the new paper remains available. Run both semantic and hybrid searches scoped to the imported paper, checking its `paper_title`, `file_name`, and page citations. Text quality is limited to standard text PDFs; no OCR or table extraction is included. Do not upload sensitive/private PDFs to publicly accessible instances.
