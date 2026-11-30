from unittest.mock import patch

import pytest
from pypdf import PdfWriter

from src.pdf_reader import clean_page_text, read_many_pdfs, read_pdf_pages


class FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class FakeReader:
    is_encrypted = False

    def __init__(self, pages):
        self.pages = [FakePage(text) for text in pages]


def test_normalizes_whitespace():
    assert clean_page_text("  hello  \n\n  world  ") == "hello world"


def test_keeps_source_page_numbers_when_blank_page_skipped(tmp_path):
    pdf = tmp_path / "example_paper.pdf"
    pdf.touch()
    with patch("src.pdf_reader.PdfReader", return_value=FakeReader(["first", "", "last\n line"])):
        pages = read_pdf_pages(str(pdf), "Example Paper")

    assert [page["page_number"] for page in pages] == [1, 3]
    assert [page["text"] for page in pages] == ["first", "last line"]
    assert pages[0]["paper_title"] == "Example Paper"
    assert pages[0]["file_name"] == "example_paper.pdf"


def test_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        read_pdf_pages(str(tmp_path / "missing.pdf"))


def test_rejects_empty_title(tmp_path):
    pdf = tmp_path / "file.pdf"
    pdf.touch()
    with pytest.raises(ValueError, match="Paper title"):
        read_pdf_pages(str(pdf), "  ")


def test_rejects_scanned_or_blank_pdf(tmp_path):
    pdf = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf.open("wb") as output:
        writer.write(output)

    with pytest.raises(ValueError, match="No extractable text.*OCR"):
        read_pdf_pages(str(pdf))


def test_rejects_encrypted_pdf(tmp_path):
    pdf = tmp_path / "encrypted.pdf"
    pdf.touch()
    reader = FakeReader(["secret"])
    reader.is_encrypted = True
    with patch("src.pdf_reader.PdfReader", return_value=reader):
        with pytest.raises(ValueError, match="Encrypted PDF"):
            read_pdf_pages(str(pdf))


def test_corrupt_pdf_reports_source(tmp_path):
    pdf = tmp_path / "corrupt.pdf"
    pdf.write_bytes(b"not a PDF")
    with pytest.raises(ValueError, match="Could not extract text.*corrupt.pdf"):
        read_pdf_pages(str(pdf))


def test_multiple_pdfs_keep_order(tmp_path):
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    first.touch()
    second.touch()
    with patch("src.pdf_reader.PdfReader", side_effect=[FakeReader(["alpha"]), FakeReader(["beta"]) ]):
        result = read_many_pdfs([{"path": str(first)}, {"path": str(second), "title": "Second"}])
    assert [page["paper_title"] for page in result] == ["First", "Second"]
    assert [page["text"] for page in result] == ["alpha", "beta"]
