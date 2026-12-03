import sqlite3
from pathlib import Path

import pytest

from src.document_catalog import catalog_summary, stable_document_id, sync_sample_documents


def corpus(tmp_path):
    pdfs = []
    chunks = []
    for title, filename, pages in [("BERT", "bert.pdf", 2), ("LoRA", "lora.pdf", 1)]:
        path = tmp_path / filename
        path.write_bytes(("source " + title).encode())
        pdfs.append({"path": str(path), "title": title})
        for page in range(1, pages + 1):
            chunks.append({"chunk_id": f"{title}_{page}_1", "paper_title": title,
                           "file_name": filename, "page_number": page, "chunk_number": 1})
    return pdfs, chunks


def test_catalog_records_and_citations(tmp_path):
    papers, chunks = corpus(tmp_path)
    db = tmp_path / "library" / "metadata.sqlite"
    assert catalog_summary(db)["ready"] is False
    summary = sync_sample_documents(papers, chunks, db)
    assert summary == {"ready": True, "document_count": 2, "page_count": 3, "chunk_count": 3}
    with sqlite3.connect(db) as conn:
        rows = conn.execute("""
            SELECT d.title, l.chunk_id, l.page_number
            FROM chunk_locations l JOIN documents d USING(document_id)
            ORDER BY d.title, l.page_number
        """).fetchall()
    assert rows == [("BERT", "BERT_1_1", 1), ("BERT", "BERT_2_1", 2), ("LoRA", "LoRA_1_1", 1)]


def test_repeat_sync_preserves_document_identity_and_created_time(tmp_path):
    papers, chunks = corpus(tmp_path)
    db = tmp_path / "metadata.sqlite"
    sync_sample_documents(papers, chunks, db)
    with sqlite3.connect(db) as conn:
        original = conn.execute("SELECT document_id, created_at FROM documents ORDER BY title").fetchall()
    sync_sample_documents(list(reversed(papers)), list(reversed(chunks)), db)
    with sqlite3.connect(db) as conn:
        repeated = conn.execute("SELECT document_id, created_at FROM documents ORDER BY title").fetchall()
        count = conn.execute("SELECT COUNT(*) FROM chunk_locations").fetchone()[0]
    assert repeated == original
    assert count == len(chunks)


def test_changed_file_preserves_document_id_but_updates_hash(tmp_path):
    papers, chunks = corpus(tmp_path)
    db = tmp_path / "metadata.sqlite"
    sync_sample_documents(papers, chunks, db)
    with sqlite3.connect(db) as conn:
        before = conn.execute("SELECT document_id, content_sha256 FROM documents WHERE title='BERT'").fetchone()
    Path(papers[0]["path"]).write_bytes(b"updated source PDF")
    sync_sample_documents(papers, chunks, db)
    with sqlite3.connect(db) as conn:
        after = conn.execute("SELECT document_id, content_sha256 FROM documents WHERE title='BERT'").fetchone()
    assert before[0] == after[0] == stable_document_id(papers[0]["path"])
    assert before[1] != after[1]


def test_unknown_chunk_rejected_without_modifying_existing_catalog(tmp_path):
    papers, chunks = corpus(tmp_path)
    db = tmp_path / "metadata.sqlite"
    sync_sample_documents(papers, chunks, db)
    bad = chunks + [{**chunks[0], "chunk_id": "ghost", "paper_title": "Ghost"}]
    with pytest.raises(ValueError, match="unknown PDF"):
        sync_sample_documents(papers, bad, db)
    assert catalog_summary(db)["chunk_count"] == len(chunks)


def test_duplicate_chunk_ids_rejected(tmp_path):
    papers, chunks = corpus(tmp_path)
    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        sync_sample_documents(papers, chunks + [chunks[0]], tmp_path / "catalog.sqlite")


def test_removed_sample_is_pruned_but_not_other_documents(tmp_path):
    papers, chunks = corpus(tmp_path)
    db = tmp_path / "metadata.sqlite"
    sync_sample_documents(papers, chunks, db)
    with sqlite3.connect(db) as conn:
        conn.execute("""
            INSERT INTO documents(document_id, source_key, source_type, title, file_name,
              content_sha256, size_bytes, page_count, chunk_count)
            VALUES('future','some-file','uploaded','Personal','personal.pdf','abc',1,0,0)
        """)
    sync_sample_documents(papers[:1], chunks[:2], db)
    with sqlite3.connect(db) as conn:
        titles = [row[0] for row in conn.execute("SELECT title FROM documents ORDER BY title")]
    assert titles == ["BERT", "Personal"]


def test_failed_write_rolls_back_catalog_update(tmp_path):
    papers, chunks = corpus(tmp_path)
    db = tmp_path / "metadata.sqlite"
    sync_sample_documents(papers, chunks, db)
    # Collide with existing BERT chunk ID while assigning it to LoRA.
    bad = [dict(chunk) for chunk in chunks]
    bad[2]["chunk_id"] = "BERT_1_1"
    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        sync_sample_documents(papers, bad, db)
    assert catalog_summary(db)["chunk_count"] == 3


def test_same_pdf_path_cannot_be_indexed_under_two_titles(tmp_path):
    papers, chunks = corpus(tmp_path)
    same_file = {"path": papers[0]["path"], "title": "Different title"}
    with pytest.raises(ValueError, match="path appears more than once"):
        sync_sample_documents(papers + [same_file], chunks, tmp_path / "catalog.sqlite")
