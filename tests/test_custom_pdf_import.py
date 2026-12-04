"""End-to-end building blocks for importing one user-owned text PDF."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from api.library_routes import create_library_router
from src.document_catalog import (
    catalog_summary, contains_document_hash, list_uploaded_documents,
    register_uploaded_document,
)
from src.library_uploads import InvalidPDF, DuplicatePDF, checked_upload_path, store_text_pdf


def text_pdf() -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 50 700 Td (Novel scientific evidence) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    stream = io.BytesIO()
    writer.write(stream)
    result = stream.getvalue()
    assert "Novel scientific evidence" in (PdfReader(io.BytesIO(result)).pages[0].extract_text() or "")
    return result


def test_upload_is_content_addressed_and_duplicate_bytes_are_reused(tmp_path):
    raw = text_pdf()
    root = tmp_path / "uploads"
    first = store_text_pdf(io.BytesIO(raw), "C:\\secret\\study.pdf", root=root)
    second = store_text_pdf(io.BytesIO(raw), "another.pdf", root=root)
    assert first.created and not second.created
    assert first.path == second.path
    assert first.path.name == f"{first.sha256}.pdf"
    assert first.path.read_bytes() == raw
    assert first.original_name == "study.pdf"
    assert not list(root.glob(".incoming-*"))


@pytest.mark.parametrize("name,contents,error", [
    ("notpdf.txt", b"not a PDF", "Select a .pdf"),
    ("bad.pdf", b"not a PDF", "not a valid PDF"),
    ("empty.pdf", b"", "not a valid PDF"),
])
def test_invalid_upload_rejected_and_staging_deleted(tmp_path, name, contents, error):
    root = tmp_path / "uploads"
    with pytest.raises(InvalidPDF, match=error):
        store_text_pdf(io.BytesIO(contents), name, root=root)
    assert list(root.iterdir()) == [] if root.exists() else True


def test_blank_pdf_rejected(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    stream = io.BytesIO()
    writer.write(stream)
    with pytest.raises(InvalidPDF, match="No selectable text"):
        store_text_pdf(io.BytesIO(stream.getvalue()), "blank.pdf", root=tmp_path)
    assert not list(tmp_path.glob("*.pdf"))


def test_upload_size_limit_and_cleanup(tmp_path, monkeypatch):
    from src import library_uploads
    monkeypatch.setattr(library_uploads, "MAX_PDF_BYTES", 64)
    with pytest.raises(InvalidPDF, match="15 MB"):
        store_text_pdf(io.BytesIO(b"%PDF-" + b"x" * 100), "big.pdf", root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_catalog_stores_upload_and_citations(tmp_path):
    stored = store_text_pdf(io.BytesIO(text_pdf()), "study.pdf", root=tmp_path / "uploads")
    db_path = tmp_path / "metadata.sqlite"
    title = "Novel study [upload abc12345]"
    chunks = [{
        "chunk_id": stored.sha256 + "_page_1_chunk_1",
        "paper_title": title,
        "file_name": stored.path.name,
        "page_number": 1,
        "chunk_number": 1,
    }]
    document_id = register_uploaded_document(stored.path, title, chunks, 1, db_path=db_path)
    assert document_id.startswith("doc_")
    assert catalog_summary(db_path) == {
        "ready": True, "document_count": 1, "page_count": 1, "chunk_count": 1,
    }
    assert contains_document_hash(stored.sha256, db_path)
    assert len(list_uploaded_documents(db_path)) == 1
    with pytest.raises(DuplicatePDF, match="already"):
        register_uploaded_document(stored.path, title, chunks, 1, db_path=db_path)


def test_catalog_rejects_inconsistent_citation(tmp_path):
    stored = store_text_pdf(io.BytesIO(text_pdf()), "study.pdf", root=tmp_path / "uploads")
    with pytest.raises(ValueError, match="citation"):
        register_uploaded_document(stored.path, "Study", [{
            "chunk_id": "bad", "paper_title": "Study", "file_name": "not-the-source.pdf",
            "page_number": 1, "chunk_number": 1,
        }], 1, db_path=tmp_path / "meta.sqlite")


def test_catalog_path_must_be_in_upload_folder(tmp_path):
    root = tmp_path / "uploads"
    root.mkdir()
    with pytest.raises(RuntimeError, match="Invalid"):
        checked_upload_path(str(tmp_path / "outside.pdf"), root=root)


class FakeService:
    def import_pdf(self, source, filename, title=None):
        if filename == "duplicate.pdf":
            raise DuplicatePDF("Already imported")
        if filename == "invalid.pdf":
            raise InvalidPDF("Invalid PDF")
        return {"document_id": "doc_test", "title": title or filename, "chunk_count": 1}


@pytest.fixture
def upload_client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PAPERLENS_ENABLE_UPLOADS", "1")
    monkeypatch.setenv("PAPERLENS_UPLOAD_TOKEN", "testing-secret")
    app = FastAPI()
    app.include_router(create_library_router(FakeService()))
    return TestClient(app)


def test_upload_api_requires_valid_token(upload_client):
    args = {"files": {"file": ("test.pdf", b"%PDF-stub", "application/pdf")}}
    assert upload_client.post("/api/library/upload", **args).status_code == 401
    assert upload_client.post("/api/library/upload", headers={
        "X-PaperLens-Upload-Token": "testing-secret"
    }, **args).status_code == 201


def test_upload_api_disabled_by_default(upload_client, monkeypatch):
    monkeypatch.delenv("PAPERLENS_ENABLE_UPLOADS")
    assert upload_client.post("/api/library/upload", files={
        "file": ("test.pdf", b"%PDF-stub", "application/pdf")
    }).status_code == 403


def test_upload_api_returns_duplicate_and_invalid_status(upload_client):
    headers = {"X-PaperLens-Upload-Token": "testing-secret"}
    for name, status in [("duplicate.pdf", 409), ("invalid.pdf", 400)]:
        response = upload_client.post("/api/library/upload", headers=headers, files={
            "file": (name, b"%PDF-stub", "application/pdf")
        })
        assert response.status_code == status


def test_index_extension_uses_prior_vectors_without_reembedding(monkeypatch):
    pytest.importorskip("faiss")
    pytest.importorskip("rank_bm25")
    pytest.importorskip("sentence_transformers")
    from api import paper_service

    service = paper_service.PaperLensService()
    service.state = {
        "chunks": [{"chunk_id": "old", "paper_title": "BERT"}],
        "embeddings": np.ones((1, 4), dtype=np.float32),
        "paper_count": 5, "page_count": 119, "chunk_count": 1,
        "scope_cache": {("BERT",): object()},
    }
    built = []
    monkeypatch.setattr(paper_service, "build_search_index", lambda vectors: built.append(len(vectors)) or object())
    monkeypatch.setattr(paper_service, "build_bm25_index", lambda chunks: object())
    extended = service._extend_index(
        service.state,
        [{"chunk_id": "new", "paper_title": "New"}],
        np.ones((1, 4), dtype=np.float32), 1,
    )
    assert built == [2]
    assert extended["chunk_count"] == 2
    assert extended["paper_count"] == 6
    assert extended["scope_cache"] == {}
    assert service.state["chunk_count"] == 1  # Atomic replacement, no in-place mutation.
