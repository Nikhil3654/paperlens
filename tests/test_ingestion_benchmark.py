import csv
import json

import pytest
from pypdf import PdfWriter

from scripts import ingestion_benchmark as benchmark


def make_pdf(path, page_count=2):
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)



def test_blank_pdf_is_reported_not_silently_dropped(tmp_path):
    make_pdf(tmp_path / "blank.pdf")

    report = benchmark.evaluate_directory(tmp_path)
    summary = report["summary"]
    record = report["files"][0]

    assert summary["file_count"] == 1
    assert summary["successful_files"] == 0
    assert record["total_pages"] == 2
    assert record["text_pages"] == 0
    assert record["textless_pages"] == [1, 2]
    assert record["page_coverage"] == 0.0
    assert record["error"] == "No extractable text found in PDF"
    assert record["sha256"]



def test_page_coverage_preserves_original_page_numbers(tmp_path, monkeypatch):
    make_pdf(tmp_path / "sample.pdf", 3)
    monkeypatch.setattr(benchmark, "read_pdf_pages", lambda path: [
        {"page_number": 1, "text": "Hello world"},
        {"page_number": 3, "text": "Second finding"},
    ])
    report = benchmark.evaluate_directory(tmp_path)
    record = report["files"][0]
    assert record["textless_pages"] == [2]
    assert record["page_coverage"] == pytest.approx(2 / 3)


def test_reference_matches_correct_page_only(tmp_path, monkeypatch):
    make_pdf(tmp_path / "paper.pdf")
    monkeypatch.setattr(benchmark, "read_pdf_pages", lambda path: [
        {"page_number": 1, "text": "Key result here"},
        {"page_number": 2, "text": "Different result"},
    ])
    references = [
        {"file_name": "paper.pdf", "page_number": 1, "expected_text": "KEY  result here"},
        {"file_name": "paper.pdf", "page_number": 2, "expected_text": "Key result here"},
    ]
    report = benchmark.evaluate_directory(tmp_path, references)
    assert [row["matched"] for row in report["references"]] == [True, False]
    assert report["summary"]["reference_match_rate"] == 0.5


def test_invalid_reference_csv_is_rejected(tmp_path):
    path = tmp_path / "references.csv"
    path.write_text("file_name,expected_text\na.pdf,sample\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires columns"):
        benchmark.read_references(path)


def test_empty_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No PDF files"):
        benchmark.evaluate_directory(tmp_path)


def test_command_writes_report(tmp_path, monkeypatch):
    papers = tmp_path / "papers"
    papers.mkdir()
    make_pdf(papers / "paper.pdf")
    out = tmp_path / "reports" / "ingestion.json"
    assert benchmark.main(["--input", str(papers), "--output", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["file_count"] == 1
