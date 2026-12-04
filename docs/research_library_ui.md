# Browser research library (local only)

The existing PaperLens PDF search page now includes a small "Import PDFs" panel. It uses the backend endpoints introduced in the **incremental research PDF ingestion** milestone:

- `GET /api/library`: show the titles and identifiers of imported documents.
- `POST /api/library/upload`: add a selected text-based PDF to the library.
- `GET /api/papers` and `GET /api/health`: refresh the existing search selector and counts after import.

The browser upload token is entered in a password field. It is sent as the `X-PaperLens-Upload-Token` header only for a user-initiated import, and is **not stored in browser localStorage, cookies, or the repository**. It remains present in the input until the page is reloaded or the user clears it. Never share or commit that token.

## Launch

In the PowerShell **server** terminal, set the upload flags and a sufficiently random token, then start FastAPI:

```powershell
$env:PAPERLENS_ENABLE_UPLOADS = "1"
$env:PAPERLENS_UPLOAD_TOKEN = & .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
Write-Host "Upload token: $env:PAPERLENS_UPLOAD_TOKEN"
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>, enter the token displayed in the server terminal, choose a new `.pdf` (at most 15 MB and 200 pages, containing selectable text), and click **Import and index PDF**. The progress message is an activity indicator, **not** a percentage or guaranteed time estimate. After successful import, the sidebar paper checkboxes and counts should refresh automatically.

Test one newly imported paper by selecting only its checkbox and asking a question. Refresh the browser and restart FastAPI to confirm the imported paper persists. Duplicate files and unreadable/scanned PDFs display explicit error messages.

## Privacy and limitations

**Use locally or behind private access controls.** Uploads are disabled by default; the upload token protects only the ingestion endpoint. Listing and searching documents do not provide user-level isolation. Do not expose this development UI or sensitive imported PDFs on a public site without authentication, rate limits, storage quotas, and authorization for every library and search endpoint.

No OCR, PDF table interpretation, document deletion, multi-user workspaces, or true upload progress indicator are implemented at this stage. The UI adds a new script rather than rewriting the existing PDF question-answering interface. For document titles and extracted text, the existing search UI now HTML-escapes dynamic values before adding them to templates.

## Tests

```powershell
node --test tests/test_web_response.cjs tests/test_library_ui.cjs
.\.venv\Scripts\python.exe -m pytest tests/ -q
```
