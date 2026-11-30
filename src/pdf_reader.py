from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader


def clean_page_text(text: str) -> str:
    """Remove layout whitespace without changing the extracted words."""
    if not text:
        return ""

    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def read_pdf_pages(pdf_path: str, paper_title: str | None = None) -> List[Dict]:
    """Extract nonempty pages and retain their original one-based page numbers.

    Text extraction does not perform OCR. Scanned or otherwise textless PDFs
    raise an error instead of silently producing an empty search index.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    title = paper_title if paper_title is not None else path.stem.replace("_", " ").title()
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"Paper title must be a nonempty string: {path}")

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError(f"Encrypted PDF is not supported: {path}")

        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = clean_page_text(page.extract_text() or "")
            if text:
                pages.append({
                    "paper_title": title.strip(),
                    "file_name": path.name,
                    "page_number": page_number,
                    "text": text,
                })
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not extract text from PDF: {path}") from exc

    if not pages:
        raise ValueError(
            f"No extractable text found in PDF: {path}. "
            "The file may contain scanned pages and require OCR."
        )
    return pages


def read_many_pdfs(papers: List[Dict]) -> List[Dict]:
    """Extract text from each paper, failing with its source identified."""
    all_pages = []
    for paper in papers:
        all_pages.extend(read_pdf_pages(
            pdf_path=paper["path"],
            paper_title=paper.get("title"),
        ))
    return all_pages
