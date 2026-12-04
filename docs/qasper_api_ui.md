# QASPER web collection integration

QASPER is a separate **passage-retrieval** collection. It does not share the PDF
answer response, uploaded-document SQLite catalog or the SciFact verdict model.

## Prerequisites

Run the separate QASPER 50-paper pilot first on the `application` branch:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-qasper.txt
.\.venv\Scripts\python.exe -m scripts.qasper_pilot import --limit 50
.\.venv\Scripts\python.exe -m scripts.qasper_pilot build
.\.venv\Scripts\python.exe -m scripts.qasper_pilot status
```

Start FastAPI as usual, open `http://127.0.0.1:8000`, and select **QASPER
research papers (pilot)** from **Research collection**. The browser offers
all-paper and exact-paper search, semantic/hybrid retrieval, and optional
reranking. The retrieved text and section/paragraph references come from the
QASPER corpus. **These results are not verified answers or calibrated scores.**

## API

- `GET /api/qasper/status` — lazy readiness check, corpus size and index-file
  presence; `index_prepared` is a hint rather than a cryptographic check.
- `GET /api/qasper/papers` — `paper_id`, title and chunk/paragraph counts.
- `POST /api/qasper/search` — JSON with `question` (1–500 characters),
  `search_mode` (`semantic` / `hybrid`), optional `paper_id`, `top_k` (1–20)
  and optional `rerank` (default `false`). Returns `task=passage_retrieval`
  with evidence and section/paragraph citations, *not* `answer`.

```powershell
$body = @{
    question = 'What evaluation metrics are reported?'
    search_mode = 'hybrid'
    paper_id = $null
    top_k = 5
    rerank = $false
} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/api/qasper/search -Method Post -ContentType 'application/json' -Body $body
```

No QASPER model is loaded at FastAPI startup. The model/index bundle loads on
first QASPER search and is reused in memory for later requests. When the
corpus digest changes, a new bundle is loaded. Restart the server after a
full re-import if you want to free the previous in-memory bundle.

`data/qasper/` contains downloaded dataset data and local indexes and should
remain excluded from Git. Do not add annotated QASPER gold answers to the
searchable corpus or claim this is an evaluated Q&A system before running the
separate benchmark.

## Verification

1. The original PDF search must still work with and without paper filtering.
2. QASPER status must return 50 papers after import, and index presence after build.
3. Search a QASPER paper by its exact `paper_id`; results should use only that
   ID and cite sections/paragraphs rather than PDF pages.
4. Restart FastAPI and repeat a search; index files should remain usable.
5. Run `python -m pytest tests/test_qasper_routes.py tests/test_qasper_pilot.py -q`
   and `node --test tests/test_qasper_ui.cjs`.
