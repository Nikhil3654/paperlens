"""Persistent, locally generated PDF search index cache.

The cache is keyed by PDF content, embedding model revision, and chunk settings.
Only load this cache from a trusted local directory: FAISS index deserialization
is not safe for arbitrary untrusted files.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

CACHE_FORMAT = 1
CHUNK_SIZE = 220
CHUNK_OVERLAP = 40


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def fingerprint(papers: list[dict], model_name: str, model_revision: str | None) -> str:
    """Include content and source identity, not filesystem modification times."""
    sources = []
    for item in papers:
        source = Path(item["path"])
        sources.append({
            "title": item["title"],
            "filename": source.name,
            "sha256": sha256_file(source),
        })
    record = {
        "format": CACHE_FORMAT,
        "model": model_name,
        "revision": model_revision or "unlocked",
        "chunk_size": CHUNK_SIZE,
        "overlap": CHUNK_OVERLAP,
        "sources": sources,
    }
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _read(root: Path, key: str, read_index: Callable):
    directory = root / key
    try:
        metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if metadata["format"] != CACHE_FORMAT or metadata["key"] != key:
            return None
        for filename, digest in metadata["files"].items():
            if filename not in {"chunks.json", "embeddings.npy", "index.faiss"}:
                return None
            if sha256_file(directory / filename) != digest:
                return None
        if set(metadata["files"]) != {"chunks.json", "embeddings.npy", "index.faiss"}:
            return None
        chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        with (directory / "embeddings.npy").open("rb") as stream:
            vectors = np.load(stream, allow_pickle=False)
        if not isinstance(chunks, list) or not chunks or any(
            not isinstance(row, dict) or not all(field in row for field in ("chunk_id", "text", "paper_title", "page_number"))
            for row in chunks
        ):
            return None
        if (vectors.ndim != 2 or vectors.dtype != np.float32
                or len(chunks) != vectors.shape[0] or vectors.shape[1] <= 0
                or not np.isfinite(vectors).all()):
            return None
        index = read_index(directory / "index.faiss")
        if index.ntotal != len(chunks) or index.d != vectors.shape[1]:
            return None
        if not isinstance(metadata.get("page_count"), int) or metadata["page_count"] < 1:
            return None
        return chunks, vectors, index, metadata["page_count"]
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, json.JSONDecodeError):
        return None


def _write(root: Path, key: str, chunks: list[dict], embeddings: np.ndarray,
           index, page_count: int, write_index: Callable) -> None:
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=root, prefix=".index-"))
    destination = root / key
    try:
        (staging / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        with (staging / "embeddings.npy").open("wb") as output:
            np.save(output, np.asarray(embeddings, dtype=np.float32), allow_pickle=False)
        write_index(index, staging / "index.faiss")
        files = {name: sha256_file(staging / name)
                 for name in ("chunks.json", "embeddings.npy", "index.faiss")}
        (staging / "manifest.json").write_text(json.dumps({
            "format": CACHE_FORMAT, "key": key, "page_count": page_count, "files": files,
        }, indent=2), encoding="utf-8")
        if destination.exists():
            # An invalid cache is replaced only after a complete staging directory exists.
            shutil.rmtree(destination)
        os.replace(staging, destination)  # Same-drive atomic directory rename.
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def get_or_build(papers: list[dict], model_name: str, model_revision: str | None,
                 read_pages: Callable, chunk_pages: Callable, embed_chunks: Callable,
                 build_index: Callable, read_index: Callable, write_index: Callable,
                 cache_root: Path = Path("data/cache/pdf_index")):
    """Return (chunks, embeddings, index, page_count, cache_hit)."""
    key = fingerprint(papers, model_name, model_revision)
    result = _read(cache_root, key, read_index)
    if result is not None:
        return (*result, True)
    pages = read_pages(papers)
    chunks = chunk_pages(pages=pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    if not chunks:
        raise RuntimeError("No readable PDF text was extracted. Check the papers.")
    vectors = np.asarray(embed_chunks([chunk["text"] for chunk in chunks]), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
        raise ValueError("Embedding matrix does not match PDF chunks")
    index = build_index(vectors)
    if index.ntotal != len(chunks) or index.d != vectors.shape[1]:
        raise ValueError("FAISS index does not match PDF chunks")
    _write(cache_root, key, chunks, vectors, index, len(pages), write_index)
    return chunks, vectors, index, len(pages), False
