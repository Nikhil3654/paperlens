"""Optional authenticated local document ingestion endpoints."""
from __future__ import annotations

import os
import secrets

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile

from src.document_catalog import catalog_summary, list_uploaded_documents
from src.library_uploads import DuplicatePDF, InvalidPDF


def create_library_router(service):
    router = APIRouter(prefix="/api/library", tags=["research-library"])

    @router.get("")
    def library():
        return {
            "summary": catalog_summary(),
            "uploads": [
                {"document_id": item["document_id"], "title": item["title"]}
                for item in list_uploaded_documents()
            ],
        }

    @router.post("/upload", status_code=201)
    def upload_pdf(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        x_paperlens_upload_token: str | None = Header(default=None),
    ):
        if os.environ.get("PAPERLENS_ENABLE_UPLOADS") != "1":
            raise HTTPException(403, "PDF uploads are disabled")
        token = os.environ.get("PAPERLENS_UPLOAD_TOKEN")
        if not token:
            raise HTTPException(503, "Set PAPERLENS_UPLOAD_TOKEN before enabling uploads")
        if not secrets.compare_digest(x_paperlens_upload_token or "", token):
            raise HTTPException(401, "Invalid upload token")
        try:
            return service.import_pdf(file.file, filename=file.filename or "", title=title)
        except DuplicatePDF as exc:
            raise HTTPException(409, str(exc)) from exc
        except InvalidPDF as exc:
            raise HTTPException(400, str(exc)) from exc

    return router
