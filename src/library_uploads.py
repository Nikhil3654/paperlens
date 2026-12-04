"""Bounded, content-addressed storage for text-based research PDF uploads."""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

UPLOAD_DIR = Path("data/library/uploads")
MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_PDF_PAGES = 200


class InvalidPDF(ValueError):
    """The uploaded file cannot be indexed by the text-PDF pipeline."""


class DuplicatePDF(ValueError):
    """The document content is already in the research library."""


@dataclass(frozen=True)
class StoredPDF:
    path: Path
    sha256: str
    original_name: str
    created: bool


def _safe_filename(filename: str) -> str:
    # Browsers sometimes send Windows-style paths, never use them for storage.
    name = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if not name.lower().endswith(".pdf") or name.lower() == ".pdf":
        raise InvalidPDF("Select a .pdf file")
    return name[:150]


def store_text_pdf(source: BinaryIO, filename: str, root: Path = UPLOAD_DIR) -> StoredPDF:
    """Validate a PDF, then store it under its SHA-256 digest.

    The original filename is never used as a filesystem path. Failed imports
    remove their staging file. A previously stored digest is never overwritten.
    """
    name = _safe_filename(filename)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".incoming-", suffix=".pdf", dir=root)
    staged = Path(temp_name)
    size = 0
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as sink:
            while True:
                part = source.read(1024 * 1024)
                if not part:
                    break
                size += len(part)
                if size > MAX_PDF_BYTES:
                    raise InvalidPDF("PDF exceeds the 15 MB import limit")
                sink.write(part)
                digest.update(part)
        with staged.open("rb") as header:
            is_pdf = header.read(5) == b"%PDF-"
        if size < 5 or not is_pdf:
            raise InvalidPDF("The file is not a valid PDF")
        try:
            reader = PdfReader(str(staged), strict=False)
            if reader.is_encrypted:
                raise InvalidPDF("Password-protected PDFs are not supported")
            count = len(reader.pages)
            if count == 0 or count > MAX_PDF_PAGES:
                raise InvalidPDF("PDF must contain between 1 and 200 pages")
            if not any((page.extract_text() or "").strip() for page in reader.pages):
                raise InvalidPDF("No selectable text found; scanned PDFs require OCR")
        except InvalidPDF:
            raise
        except Exception as exc:
            raise InvalidPDF("Unable to read PDF pages") from exc

        hexdigest = digest.hexdigest()
        destination = root / f"{hexdigest}.pdf"
        if destination.exists():
            from src.pdf_index_cache import sha256_file
            if sha256_file(destination) != hexdigest:
                raise RuntimeError("Existing library file failed integrity check")
            return StoredPDF(destination, hexdigest, name, False)
        os.replace(staged, destination)
        return StoredPDF(destination, hexdigest, name, True)
    finally:
        staged.unlink(missing_ok=True)


def checked_upload_path(source_key: str, root: Path = UPLOAD_DIR) -> Path:
    """Catalog paths must stay inside the locally managed upload directory."""
    candidate = Path(source_key).resolve()
    if not candidate.is_relative_to(Path(root).resolve()) or candidate.suffix.lower() != ".pdf":
        raise RuntimeError("Invalid uploaded-document path in catalog")
    return candidate
