"""SQLite source/citation registry for the existing PaperLens sample PDF corpus.

This first stage records metadata for already-indexed documents. It does not
alter retrieval, implement uploads, or incrementally update FAISS embeddings.
"""
from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

from src.pdf_index_cache import sha256_file

DEFAULT_DB = Path("data/library/metadata.sqlite")


def source_key(path: str | Path) -> str:
    """A stable, repo-relative key for the existing sample PDF paths."""
    return Path(path).as_posix().replace("\\", "/")


def stable_document_id(path: str | Path) -> str:
    """Keep a document's ID stable across restarts and changes to its bytes."""
    return "doc_" + uuid.uuid5(uuid.NAMESPACE_URL, "paperlens:pdf:" + source_key(path)).hex


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            source_key TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL CHECK(source_type IN ('sample', 'uploaded', 'dataset')),
            title TEXT NOT NULL,
            file_name TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
            page_count INTEGER NOT NULL CHECK(page_count >= 0),
            chunk_count INTEGER NOT NULL CHECK(chunk_count >= 0),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS ix_documents_sha256 ON documents(content_sha256);
        CREATE TABLE IF NOT EXISTS chunk_locations (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
            page_number INTEGER NOT NULL CHECK(page_number > 0),
            chunk_number INTEGER NOT NULL CHECK(chunk_number > 0)
        );
        CREATE INDEX IF NOT EXISTS ix_chunk_document ON chunk_locations(document_id);
    """)
    return conn


def sync_sample_documents(
    papers: list[dict], chunks: list[dict], db_path: str | Path = DEFAULT_DB
) -> dict:
    """Synchronize catalog metadata after the PDF search index is successfully ready.

    Matching uses title + basename because the current chunker records those
    fields, not an explicit document ID. Reject ambiguous inputs rather than
    silently attach evidence to the wrong paper.
    """
    db_path = Path(db_path)
    records: dict[tuple[str, str], dict] = {}
    seen_paths: set[str] = set()
    for paper in papers:
        path = Path(paper["path"])
        title = paper["title"]
        identity = (title, path.name)
        if identity in records:
            raise ValueError(f"Duplicate PDF source identity: {identity!r}")
        key = source_key(path)
        if key in seen_paths:
            raise ValueError(f"PDF path appears more than once: {key}")
        seen_paths.add(key)
        records[identity] = {
            "document_id": stable_document_id(path),
            "source_key": key,
            "title": title,
            "file_name": path.name,
            "content_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "pages": set(),
            "chunks": [],
        }

    seen_chunk_ids = set()
    for chunk in chunks:
        identity = (chunk["paper_title"], chunk["file_name"])
        if identity not in records:
            raise ValueError(f"Chunk refers to an unknown PDF: {identity!r}")
        chunk_id = str(chunk["chunk_id"])
        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")
        seen_chunk_ids.add(chunk_id)
        page_number = int(chunk["page_number"])
        chunk_number = int(chunk["chunk_number"])
        if page_number <= 0 or chunk_number <= 0:
            raise ValueError(f"Invalid citation location: {chunk_id}")
        record = records[identity]
        record["pages"].add(page_number)
        record["chunks"].append((chunk_id, record["document_id"], page_number, chunk_number))

    if any(not record["chunks"] for record in records.values()):
        raise ValueError("Every indexed PDF must have at least one text chunk")

    conn = _connect(db_path)
    try:
        with conn:
            for record in records.values():
                conn.execute("""
                    INSERT INTO documents
                        (document_id, source_key, source_type, title, file_name,
                         content_sha256, size_bytes, page_count, chunk_count)
                    VALUES (?, ?, 'sample', ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(document_id) DO UPDATE SET
                        title=excluded.title,
                        file_name=excluded.file_name,
                        content_sha256=excluded.content_sha256,
                        size_bytes=excluded.size_bytes,
                        page_count=excluded.page_count,
                        chunk_count=excluded.chunk_count,
                        updated_at=CURRENT_TIMESTAMP
                """, (
                    record["document_id"], record["source_key"], record["title"],
                    record["file_name"], record["content_sha256"], record["size_bytes"],
                    len(record["pages"]), len(record["chunks"]),
                ))
                conn.execute("DELETE FROM chunk_locations WHERE document_id=?", (record["document_id"],))
                conn.executemany("""
                    INSERT INTO chunk_locations(chunk_id, document_id, page_number, chunk_number)
                    VALUES (?, ?, ?, ?)
                """, record["chunks"])

            present = {record["document_id"] for record in records.values()}
            # A future uploader/dataset collection should not be removed here.
            for (document_id,) in conn.execute("SELECT document_id FROM documents WHERE source_type='sample'"):
                if document_id not in present:
                    conn.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
        return catalog_summary(db_path)
    finally:
        conn.close()


def catalog_summary(db_path: str | Path = DEFAULT_DB) -> dict:
    """Inspect the current persisted catalog without creating a new database."""
    db_path = Path(db_path)
    if not db_path.exists():
        return {"ready": False, "document_count": 0, "page_count": 0, "chunk_count": 0}
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("""
            SELECT COUNT(*), COALESCE(SUM(page_count), 0), COALESCE(SUM(chunk_count), 0)
            FROM documents
        """).fetchone()
        return {
            "ready": True,
            "document_count": row[0],
            "page_count": row[1],
            "chunk_count": row[2],
        }
    finally:
        conn.close()


def contains_document_hash(digest: str, db_path: str | Path = DEFAULT_DB) -> bool:
    """Prevent duplicate uploads, including copies of the original five PDFs."""
    conn = _connect(Path(db_path))
    try:
        return conn.execute(
            "SELECT 1 FROM documents WHERE content_sha256=? LIMIT 1", (digest,)
        ).fetchone() is not None
    finally:
        conn.close()


def list_uploaded_documents(db_path: str | Path = DEFAULT_DB) -> list[dict]:
    conn = _connect(Path(db_path))
    try:
        rows = conn.execute(
            "SELECT document_id, source_key, title, content_sha256 "
            "FROM documents WHERE source_type='uploaded' ORDER BY document_id"
        ).fetchall()
        return [dict(zip(("document_id", "source_key", "title", "content_sha256"), row))
                for row in rows]
    finally:
        conn.close()


def register_uploaded_document(
    path: str | Path, title: str, chunks: list[dict], page_count: int,
    db_path: str | Path = DEFAULT_DB,
) -> str:
    """Register a fully indexed upload and its page-citation mapping atomically."""
    path = Path(path)
    if not chunks or page_count < 1:
        raise ValueError("Cannot register an empty document")
    digest = sha256_file(path)
    document_id = stable_document_id(path)
    locations = []
    seen = set()
    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        page = int(chunk["page_number"])
        number = int(chunk["chunk_number"])
        if (chunk_id in seen or page < 1 or page > page_count or number < 1
                or chunk["file_name"] != path.name or chunk["paper_title"] != title):
            raise ValueError("Uploaded chunk citation is inconsistent")
        seen.add(chunk_id)
        locations.append((chunk_id, document_id, page, number))

    conn = _connect(Path(db_path))
    try:
        with conn:
            if conn.execute(
                "SELECT 1 FROM documents WHERE content_sha256=? LIMIT 1", (digest,)
            ).fetchone() is not None:
                from src.library_uploads import DuplicatePDF
                raise DuplicatePDF("This PDF is already in the research library")
            conn.execute("""
                INSERT INTO documents (
                    document_id, source_key, source_type, title, file_name,
                    content_sha256, size_bytes, page_count, chunk_count
                ) VALUES (?, ?, 'uploaded', ?, ?, ?, ?, ?, ?)
            """, (document_id, source_key(path), title, path.name,
                  digest, path.stat().st_size, page_count, len(chunks)))
            conn.executemany("""
                INSERT INTO chunk_locations (chunk_id, document_id, page_number, chunk_number)
                VALUES (?, ?, ?, ?)
            """, locations)
        return document_id
    finally:
        conn.close()
