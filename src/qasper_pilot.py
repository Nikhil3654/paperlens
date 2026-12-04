"""Deterministic QASPER training-corpus adapter (no gold QA annotations).

QASPER citations refer to sections and paragraphs, never invented PDF pages.
The searchable corpus deliberately excludes the `qas` field and all answers.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

from src.text_chunks import split_words_with_overlap

FORMAT_VERSION = 1
DATASET = "allenai/qasper"
# Verified Hugging Face repo commit containing the Parquet train split.
DEFAULT_REVISION = "91bc63e221475d59a6e17e4299fbfc5a919d7c7a"
DEFAULT_ROOT = Path("data/qasper/pilot")


def _normalise_text(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _sections(full_text: object):
    """Accept both HF struct-of-lists and row-wise list-of-structs."""
    if isinstance(full_text, Mapping):
        names = full_text.get("section_name", [])
        paragraphs = full_text.get("paragraphs", [])
        if not isinstance(names, list) or not isinstance(paragraphs, list) or len(names) != len(paragraphs):
            raise ValueError("Malformed QASPER full_text section/paragraph arrays")
        yield from zip(names, paragraphs)
    elif isinstance(full_text, list):
        for section in full_text:
            if not isinstance(section, Mapping):
                raise ValueError("Malformed QASPER section")
            yield section.get("section_name", ""), section.get("paragraphs", [])
    else:
        raise ValueError("Missing QASPER full_text")


def build_corpus(records: Iterable[Mapping], limit: int = 50, *, revision: str = DEFAULT_REVISION) -> dict:
    """Make reproducible section/paragraph-aligned training data, without labels."""
    if not 1 <= limit <= 888:
        raise ValueError("limit must be between 1 and 888 training papers")
    rows = list(records)
    if len(rows) < limit:
        raise ValueError(f"Only {len(rows)} papers were available; {limit} requested")
    if any(not isinstance(row, Mapping) or not str(row.get("id", "")).strip() for row in rows):
        raise ValueError("Each QASPER paper requires a nonempty id")
    rows.sort(key=lambda row: str(row["id"]))
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate QASPER paper IDs")

    papers, paragraphs, chunks = [], [], []
    for paper in rows[:limit]:
        paper_id = str(paper["id"])
        title = _normalise_text(paper.get("title"))
        if not title:
            raise ValueError(f"Paper {paper_id!r} has no title")
        token = hashlib.sha256(paper_id.encode("utf-8")).hexdigest()[:20]
        count_before = len(chunks)
        para_count_before = len(paragraphs)

        sections = [("Abstract", [paper.get("abstract", "")])]
        sections.extend(_sections(paper.get("full_text")))
        for section_idx, (section_name, items) in enumerate(sections):
            if not isinstance(items, list):
                raise ValueError(f"Malformed paragraphs in {paper_id!r}")
            label = _normalise_text(section_name) or "Untitled section"
            for paragraph_idx, paragraph in enumerate(items, start=1):
                content = _normalise_text(paragraph)
                if not content:
                    continue
                paragraph_id = f"qasper_{token}_s{section_idx}_p{paragraph_idx}"
                paragraphs.append({
                    "paragraph_id": paragraph_id,
                    "paper_id": paper_id,
                    "section_index": section_idx,
                    "section_name": label,
                    "paragraph_index": paragraph_idx,
                    "text": content,
                })
                for part_idx, words in enumerate(split_words_with_overlap(content.split(), chunk_size=220, overlap=40), start=1):
                    chunks.append({
                        "chunk_id": f"{paragraph_id}_c{part_idx}",
                        "paragraph_id": paragraph_id,
                        "paper_id": paper_id,
                        "paper_title": title,
                        "section_index": section_idx,
                        "section_name": label,
                        "paragraph_index": paragraph_idx,
                        "part_index": part_idx,
                        "text": " ".join(words),
                    })
        if len(chunks) == count_before:
            raise ValueError(f"Paper {paper_id!r} contains no readable text")
        papers.append({
            "paper_id": paper_id, "title": title,
            "paragraph_count": len(paragraphs) - para_count_before,
            "chunk_count": len(chunks) - count_before,
        })
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    return {
        "format": FORMAT_VERSION,
        "dataset": DATASET,
        "split": "train",
        "revision": revision,
        "papers": papers,
        "paragraphs": paragraphs,
        "chunks": chunks,
    }


def _serialize(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, contents: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".qasper-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def save_corpus(corpus: dict, root: Path = DEFAULT_ROOT) -> dict:
    data = _serialize(corpus)
    manifest = {
        "format": FORMAT_VERSION,
        "dataset": DATASET,
        "split": "train",
        "revision": corpus["revision"],
        "papers": len(corpus["papers"]),
        "paragraphs": len(corpus["paragraphs"]),
        "chunks": len(corpus["chunks"]),
        "corpus_sha256": sha256_bytes(data),
    }
    # Manifest is published last: a half-written corpus cannot validate.
    _atomic_write(root / "corpus.json", data)
    _atomic_write(root / "manifest.json", _serialize(manifest))
    return manifest


def load_corpus(root: Path = DEFAULT_ROOT) -> tuple[dict, dict]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data = (root / "corpus.json").read_bytes()
    if manifest.get("format") != FORMAT_VERSION or sha256_bytes(data) != manifest.get("corpus_sha256"):
        raise ValueError("QASPER pilot corpus checksum or format mismatch; re-import it")
    corpus = json.loads(data)
    if (corpus.get("format") != FORMAT_VERSION or corpus.get("dataset") != DATASET
            or corpus.get("split") != "train" or "qas" in corpus):
        raise ValueError("Invalid QASPER pilot corpus")
    if (len(corpus["papers"]) != manifest["papers"] or len(corpus["chunks"]) != manifest["chunks"]
            or len(corpus["paragraphs"]) != manifest["paragraphs"]):
        raise ValueError("QASPER pilot manifest counts differ from corpus")
    return corpus, manifest


def read_local_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        if isinstance(value.get("papers"), list):
            return value["papers"]
        # Official downloaded QASPER JSON is sometimes keyed by paper ID.
        if all(isinstance(item, dict) for item in value.values()):
            return [{"id": key, **item} for key, item in value.items()]
    raise ValueError("Expected JSONL rows, a JSON list, or a JSON mapping of paper IDs")


def load_hf_rows(revision: str = DEFAULT_REVISION) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install QASPER import dependency: pip install 'datasets>=3,<5'") from exc
    return [dict(row) for row in load_dataset(DATASET, split="train", revision=revision)]
