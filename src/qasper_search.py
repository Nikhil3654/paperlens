"""Independent QASPER pilot FAISS/BM25 index and section-aware retrieval."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from functools import lru_cache

import numpy as np

from src.qasper_pilot import DEFAULT_ROOT, _serialize, load_corpus, sha256_bytes

MODEL_NAME = "BAAI/bge-small-en-v1.5"
INDEX_FORMAT = 1


def index_key(corpus_digest: str, model_name: str = MODEL_NAME) -> str:
    return hashlib.sha256(_serialize({
        "format": INDEX_FORMAT, "corpus": corpus_digest,
        "model": model_name, "normalised": True,
    })).hexdigest()


def _index_dir(root: Path, digest: str) -> Path:
    return root / "indexes" / index_key(digest)


def _validate_index(chunks: list[dict], root: Path, digest: str):
    """Return vectors/index only after checking hashes; never load unverified FAISS."""
    import faiss
    directory = _index_dir(root, digest)
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("format") != INDEX_FORMAT or manifest.get("corpus_sha256") != digest
                or manifest.get("model") != MODEL_NAME or manifest.get("chunks") != len(chunks)):
            return None
        for filename in ("embeddings.npy", "index.faiss"):
            if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != manifest["files"][filename]:
                return None
        with (directory / "embeddings.npy").open("rb") as handle:
            vectors = np.load(handle, allow_pickle=False)
        if (vectors.dtype != np.float32 or vectors.ndim != 2 or len(vectors) != len(chunks)
                or not np.isfinite(vectors).all()):
            return None
        faiss_index = faiss.read_index(str(directory / "index.faiss"))
        if faiss_index.ntotal != len(chunks) or faiss_index.d != vectors.shape[1]:
            return None
        return vectors, faiss_index
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def _write_index(root: Path, digest: str, vectors: np.ndarray, index) -> None:
    import faiss
    indexes = root / "indexes"
    indexes.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".qasper-index-", dir=indexes))
    destination = _index_dir(root, digest)
    try:
        with (staging / "embeddings.npy").open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        faiss.write_index(index, str(staging / "index.faiss"))
        hashes = {
            filename: hashlib.sha256((staging / filename).read_bytes()).hexdigest()
            for filename in ("embeddings.npy", "index.faiss")
        }
        (staging / "manifest.json").write_bytes(_serialize({
            "format": INDEX_FORMAT, "corpus_sha256": digest,
            "model": MODEL_NAME, "chunks": len(vectors), "files": hashes,
        }))
        if destination.exists():
            # Preserve the existing entry if publishing a replacement fails.
            backup = indexes / f".previous-{uuid.uuid4().hex}"
            os.replace(destination, backup)
            try:
                os.replace(staging, destination)
            except OSError:
                os.replace(backup, destination)
                raise
            else:
                shutil.rmtree(backup)
        else:
            os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_or_build_index(root: Path = DEFAULT_ROOT):
    """Return (corpus, index, vectors, model, hit); never re-embed on cache hit."""
    from src.search_index import build_search_index, embed_texts, load_embedding_model
    corpus, manifest = load_corpus(root)
    chunks = corpus["chunks"]
    if not chunks:
        raise ValueError("Empty QASPER pilot")
    cached = _validate_index(chunks, root, manifest["corpus_sha256"])
    model = load_embedding_model(MODEL_NAME)
    if cached is not None:
        vectors, index = cached
        return corpus, index, vectors, model, True
    vectors = np.asarray(embed_texts([c["text"] for c in chunks], model=model), dtype=np.float32)
    if len(vectors) != len(chunks) or vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("QASPER embeddings are invalid")
    index = build_search_index(vectors)
    _write_index(root, manifest["corpus_sha256"], vectors, index)
    return corpus, index, vectors, model, False


def select_papers(chunks: list[dict], vectors: np.ndarray, paper_id: str | None):
    """Select aligned vector positions; never mix global FAISS IDs with filtered chunks."""
    if paper_id is None:
        return chunks, vectors
    positions = [i for i, chunk in enumerate(chunks) if chunk["paper_id"] == paper_id]
    if not positions:
        raise ValueError(f"Unknown QASPER paper ID: {paper_id}")
    return [chunks[i] for i in positions], vectors[positions]


@lru_cache(maxsize=1)
def _cached_qasper_reranker():
    """Load the optional reranker once per process, not once per question."""
    from src.reranker import load_reranker
    return load_reranker()


def query_pilot(question: str, root: Path = DEFAULT_ROOT, *, mode: str = "hybrid",
                top_k: int = 5, paper_id: str | None = None, rerank: bool = False,
                loaded_bundle=None):
    from src.hybrid_search import build_bm25_index, rrf_hybrid_search_chunks
    from src.search_index import build_search_index, search_chunks
    if not question.strip() or len(question) > 500:
        raise ValueError("Question must contain 1–500 characters")
    if mode not in {"semantic", "hybrid"} or not 1 <= top_k <= 20:
        raise ValueError("Mode must be semantic/hybrid and top_k between 1 and 20")

    corpus, full_index, vectors, model, cache_hit = (
        load_or_build_index(root) if loaded_bundle is None else loaded_bundle
    )
    chunks, scoped_vectors = select_papers(corpus["chunks"], vectors, paper_id)
    index = full_index if paper_id is None else build_search_index(scoped_vectors)
    if mode == "semantic":
        results = search_chunks(question, chunks, model, index, top_k=top_k if not rerank else max(10, top_k))
    else:
        results = rrf_hybrid_search_chunks(
            question, chunks, model, index, build_bm25_index(chunks),
            top_k=top_k if not rerank else max(10, top_k),
        )
    if rerank:
        from src.reranker import rerank_chunks
        results = rerank_chunks(question, results, _cached_qasper_reranker(), top_k=top_k)
    return {
        "query": question, "mode": mode,
        "index_cache_hit": cache_hit, "corpus_papers": len(corpus["papers"]),
        "searched_paper_id": paper_id,
        "results": [{
            "chunk_id": chunk["chunk_id"],
            "paper_id": chunk["paper_id"],
            "paper_title": chunk["paper_title"],
            "section_name": chunk["section_name"],
            "paragraph_index": chunk["paragraph_index"],
            "part_index": chunk["part_index"],
            "text": chunk["text"],
            "citation": (f"{chunk['paper_title']} — {chunk['section_name']}, "
                         f"paragraph {chunk['paragraph_index']}"),
            "score": chunk.get("rerank_score", chunk.get("rrf_score", chunk.get("search_score"))),
        } for chunk in results[:top_k]],
    }
