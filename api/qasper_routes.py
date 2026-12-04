"""Read-only QASPER pilot endpoints. Loading models is deferred until search."""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.qasper_pilot import DEFAULT_ROOT, load_corpus
from src.qasper_search import index_key, load_or_build_index, query_pilot

logger = logging.getLogger(__name__)


class QasperSearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    search_mode: Literal["semantic", "hybrid"] = "hybrid"
    paper_id: str | None = Field(default=None, max_length=256)
    top_k: int = Field(default=5, ge=1, le=20)
    rerank: bool = False


def create_qasper_router(root: Path = DEFAULT_ROOT) -> APIRouter:
    """Read-only API; the QASPER corpus is prepared with the CLI, not over HTTP."""
    router = APIRouter(prefix="/api/qasper", tags=["qasper-retrieval"])

    @lru_cache(maxsize=2)
    def cached_bundle(digest: str):
        # A changed manifest digest gets a new model/index bundle. The CLI
        # remains responsible for creating and validating local corpus data.
        bundle = load_or_build_index(root)
        _, manifest = load_corpus(root)
        if manifest["corpus_sha256"] != digest:
            raise ValueError("QASPER corpus changed during index loading; retry")
        return bundle

    def get_corpus():
        try:
            return load_corpus(root)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=503,
                detail="QASPER pilot unavailable or invalid. Run the QASPER import and build commands.",
            ) from exc

    @router.get("/status")
    def status():
        try:
            corpus, manifest = load_corpus(root)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return {
                "ready": False, "paper_count": 0, "chunk_count": 0,
                "index_prepared": False,
                "message": "Import and build the QASPER pilot with scripts.qasper_pilot.",
            }
        # Presence-only hint: a search still verifies index hashes before use.
        index_dir = root / "indexes" / index_key(manifest["corpus_sha256"])
        index_prepared = all(
            (index_dir / name).is_file()
            for name in ("manifest.json", "index.faiss", "embeddings.npy")
        )
        return {
            "ready": True,
            "paper_count": len(corpus["papers"]),
            "chunk_count": len(corpus["chunks"]),
            "index_prepared": index_prepared,
            "dataset": corpus["dataset"],
            "split": corpus["split"],
            "corpus_sha256": manifest["corpus_sha256"],
            "task": "passage_retrieval",
        }

    @router.get("/papers")
    def papers():
        corpus, _ = get_corpus()
        return {"papers": corpus["papers"], "paper_count": len(corpus["papers"])}

    @router.post("/search")
    def search(request: QasperSearchRequest):
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "Question cannot be empty")
        if request.paper_id is not None and not request.paper_id.strip():
            raise HTTPException(422, "paper_id must be nonempty or null")
        _, manifest = get_corpus()
        try:
            bundle = cached_bundle(manifest["corpus_sha256"])
            result = query_pilot(
                question, root=root, mode=request.search_mode,
                top_k=request.top_k, paper_id=request.paper_id,
                rerank=request.rerank, loaded_bundle=bundle,
            )
        except ValueError as exc:
            if str(exc).startswith("Unknown QASPER paper ID:"):
                raise HTTPException(404, str(exc)) from exc
            raise HTTPException(503, "QASPER index unavailable; inspect the server logs") from exc
        except OSError as exc:
            logger.exception("Could not read QASPER pilot index")
            raise HTTPException(503, "QASPER index unavailable; inspect the server logs") from exc
        return {**result, "task": "passage_retrieval", "source_format": "section_paragraph"}

    return router
