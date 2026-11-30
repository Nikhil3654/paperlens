"""Measure PDF text extraction coverage and optional page-level reference matches.

Run from the repository root:
    python -m scripts.ingestion_benchmark --input data/papers --output reports/ingestion.json

This is an extraction diagnostic, not an OCR or layout-accuracy benchmark.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader

from src.pdf_reader import read_pdf_pages


def normalize_text(text):
    """Normalize whitespace and case for a conservative exact-passage check."""
    return " ".join(text.casefold().split())


def read_references(path):
    """Load manually reviewed passages keyed by filename and one-based PDF page."""
    if path is None:
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"file_name", "page_number", "expected_text"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Reference CSV requires columns: {', '.join(sorted(required))}")
        entries = []
        for row_number, row in enumerate(reader, start=2):
            try:
                page_number = int(row["page_number"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid page number in reference row {row_number}") from exc
            if page_number < 1 or not row["file_name"].strip() or not row["expected_text"].strip():
                raise ValueError(f"Incomplete reference row {row_number}")
            entries.append({
                "file_name": row["file_name"].strip(),
                "page_number": page_number,
                "expected_text": row["expected_text"].strip(),
            })
        return entries


def measure_pdf(path):
    """Return page coverage and extracted text for a single PDF."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF")
        total_pages = len(reader.pages)
        pages = read_pdf_pages(str(path))
        page_text = {page["page_number"]: page["text"] for page in pages}
        extraction_error = (
            None if page_text else "No extractable text found in PDF"
        )
        return {
            "file_name": path.name,
            "sha256": digest,
            "total_pages": total_pages,
            "text_pages": len(page_text),
            "textless_pages": [n for n in range(1, total_pages + 1) if n not in page_text],
            "page_coverage": len(page_text) / total_pages if total_pages else 0.0,
            "extracted_characters": sum(len(text) for text in page_text.values()),
            "error": extraction_error,
        }, page_text
    except Exception as exc:
        return {
            "file_name": path.name,
            "sha256": digest,
            "total_pages": None,
            "text_pages": 0,
            "textless_pages": [],
            "page_coverage": None,
            "extracted_characters": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }, {}


def evaluate_directory(input_dir, references=None):
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"PDF directory not found: {input_dir}")
    paths = sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf")
    if not paths:
        raise ValueError(f"No PDF files in: {input_dir}")
    records = []
    text_by_file = {}
    for path in paths:
        record, page_text = measure_pdf(path)
        records.append(record)
        text_by_file[path.name] = page_text

    reference_results = []
    for reference in references or []:
        file_name = reference["file_name"]
        page_number = reference["page_number"]
        extracted = text_by_file.get(file_name, {}).get(page_number, "")
        matched = normalize_text(reference["expected_text"]) in normalize_text(extracted)
        reference_results.append({"file_name": file_name, "page_number": page_number, "matched": matched})

    total_pages = sum(item["total_pages"] or 0 for item in records)
    text_pages = sum(item["text_pages"] for item in records)
    return {
        "summary": {
            "file_count": len(records),
            "successful_files": sum(item["error"] is None for item in records),
            "total_pages": total_pages,
            "text_pages": text_pages,
            "page_coverage": text_pages / total_pages if total_pages else 0.0,
            "reference_count": len(reference_results),
            "reference_matches": sum(item["matched"] for item in reference_results),
            "reference_match_rate": (
                sum(item["matched"] for item in reference_results) / len(reference_results)
                if reference_results else None
            ),
        },
        "files": records,
        "references": reference_results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Directory containing PDF files")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON report")
    parser.add_argument("--references", type=Path, help="Optional reviewed passage CSV")
    args = parser.parse_args(argv)
    report = evaluate_directory(args.input, read_references(args.references))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
