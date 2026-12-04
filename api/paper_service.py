from pathlib import Path
from threading import RLock

import numpy as np
from urllib.request import urlretrieve

from src.answer_writer import answer_from_evidence, evidence_strength
from src.document_catalog import (
    contains_document_hash, list_uploaded_documents, register_uploaded_document,
    sync_sample_documents,
)
from src.library_uploads import (
    DuplicatePDF, InvalidPDF, checked_upload_path, store_text_pdf,
)
from src.pdf_index_cache import get_or_build, sha256_file
from src.hybrid_search import build_bm25_index, rrf_hybrid_search_chunks
from src.pdf_reader import read_many_pdfs
from src.reranker import load_reranker, rerank_chunks
from src.search_index import build_search_index, embed_texts, load_embedding_model, search_chunks
from src.text_chunks import make_text_chunks


PAPERS = [
    {
        "title": "Attention Is All You Need",
        "file": "attention_is_all_you_need.pdf",
        "url": "https://arxiv.org/pdf/1706.03762",
    },
    {
        "title": "BERT",
        "file": "bert.pdf",
        "url": "https://arxiv.org/pdf/1810.04805",
    },
    {
        "title": "Retrieval-Augmented Generation",
        "file": "retrieval_augmented_generation.pdf",
        "url": "https://arxiv.org/pdf/2005.11401",
    },
    {
        "title": "LoRA",
        "file": "lora.pdf",
        "url": "https://arxiv.org/pdf/2106.09685",
    },
    {
        "title": "Chain-of-Thought Prompting",
        "file": "chain_of_thought_prompting.pdf",
        "url": "https://arxiv.org/pdf/2201.11903",
    },
]


class PaperLensService:
    def __init__(self):
        self.state = None
        self._lock = RLock()

    def ensure_sample_papers(self):
        paper_dir = Path("data/papers")
        paper_dir.mkdir(parents=True, exist_ok=True)

        for paper in PAPERS:
            path = paper_dir / paper["file"]

            if not path.exists():
                urlretrieve(paper["url"], path)

    def build_sample_index(self):
        self.ensure_sample_papers()

        paper_inputs = [
            {
                "path": str(Path("data/papers") / paper["file"]),
                "title": paper["title"],
            }
            for paper in PAPERS
        ]

        import faiss

        embedding_model = load_embedding_model()
        chunks, embeddings, index, page_count, cache_hit = get_or_build(
            papers=paper_inputs,
            model_name="BAAI/bge-small-en-v1.5",
            model_revision=None,  # PDF-QA encoder is not yet revision-pinned.
            read_pages=read_many_pdfs,
            chunk_pages=make_text_chunks,
            embed_chunks=lambda texts: embed_texts(texts, model=embedding_model),
            build_index=build_search_index,
            read_index=lambda path: faiss.read_index(str(path)),
            write_index=lambda index, path: faiss.write_index(index, str(path)),
        )
        sync_sample_documents(paper_inputs, chunks)
        bm25_index = build_bm25_index(chunks)
        reranker = load_reranker()

        self.state = {
            "chunks": chunks,
            "embeddings": embeddings,
            "scope_cache": {},
            "embedding_model": embedding_model,
            "index": index,
            "bm25_index": bm25_index,
            "reranker": reranker,
            "paper_count": len(paper_inputs),
            "page_count": page_count,
            "index_cache_hit": cache_hit,
            "chunk_count": len(chunks),
            "uploaded_count": 0,
            "uploaded_cache_hits": 0,
        }

        # Each upload has its own immutable embedding cache. Loading the corpus
        # after restart never embeds any unchanged PDF again.
        for record in list_uploaded_documents():
            path = checked_upload_path(record["source_key"])
            if not path.is_file() or sha256_file(path) != record["content_sha256"]:
                raise RuntimeError(f"Uploaded PDF missing or changed: {path.name}")
            doc_chunks, vectors, pages, cache_hit = self._cached_document(
                path, record["title"], embedding_model
            )
            self.state = self._extend_index(self.state, doc_chunks, vectors, pages)
            self.state["uploaded_cache_hits"] += int(cache_hit)

    def ready(self):
        return self.state is not None

    def papers(self):
        if not self.ready():
            return []

        titles = sorted({chunk["paper_title"] for chunk in self.state["chunks"]})
        return titles

    def stats(self):
        if not self.ready():
            return {
                "ready": False,
                "paper_count": 0,
                "page_count": 0,
                "chunk_count": 0,
            }

        return {
            "ready": True,
            "paper_count": self.state["paper_count"],
            "page_count": self.state["page_count"],
            "chunk_count": self.state["chunk_count"],
            "index_cache_hit": self.state.get("index_cache_hit", False),
            "uploaded_count": self.state.get("uploaded_count", 0),
            "uploaded_cache_hits": self.state.get("uploaded_cache_hits", 0),
            "model": "BAAI/bge-small-en-v1.5",
            "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        }

    def _cached_document(self, path, title, model):
        """Load a per-document cache or embed only this new document."""
        import faiss

        chunks, vectors, _index, pages, hit = get_or_build(
            papers=[{"path": str(path), "title": title}],
            model_name="BAAI/bge-small-en-v1.5",
            model_revision=None,
            read_pages=read_many_pdfs,
            chunk_pages=make_text_chunks,
            embed_chunks=lambda texts: embed_texts(texts, model=model),
            build_index=build_search_index,
            read_index=lambda file: faiss.read_index(str(file)),
            write_index=lambda index, file: faiss.write_index(index, str(file)),
        )
        return chunks, vectors, pages, hit

    @staticmethod
    def _extend_index(state, new_chunks, new_vectors, page_count):
        """Build a replacement search state from existing vectors, not new inference."""
        if not new_chunks or not len(new_vectors):
            raise ValueError("Imported PDF contained no searchable chunks")
        existing_ids = {row["chunk_id"] for row in state["chunks"]}
        if any(row["chunk_id"] in existing_ids for row in new_chunks):
            raise ValueError("Document chunk IDs collide with the library")
        if new_vectors.shape[1] != state["embeddings"].shape[1]:
            raise ValueError("Uploaded embeddings have incompatible dimensions")
        combined_chunks = state["chunks"] + new_chunks
        combined_vectors = np.concatenate([state["embeddings"], new_vectors], axis=0)
        return {
            **state,
            "chunks": combined_chunks,
            "embeddings": combined_vectors,
            "index": build_search_index(combined_vectors),
            "bm25_index": build_bm25_index(combined_chunks),
            "scope_cache": {},  # Old paper-specific indexes are now obsolete.
            "paper_count": state["paper_count"] + 1,
            "page_count": state["page_count"] + page_count,
            "chunk_count": len(combined_chunks),
            "uploaded_count": state.get("uploaded_count", 0) + 1,
        }

    def import_pdf(self, source, filename, title=None):
        """Index a single new PDF without re-embedding earlier documents."""
        with self._lock:
            if not self.ready():
                self.build_sample_index()
            stored = store_text_pdf(source, filename)
            try:
                if contains_document_hash(stored.sha256):
                    raise DuplicatePDF("This PDF is already in the research library")
                display_title = " ".join((title or Path(stored.original_name).stem).split())
                if not display_title or len(display_title) > 120:
                    raise InvalidPDF("Document title must contain 1–120 characters")
                # A stable suffix prevents selection ambiguity with existing titles.
                display_title = f"{display_title} [upload {stored.sha256[:8]}]"
                if display_title in self.papers():
                    raise InvalidPDF("A paper with this title already exists")
                chunks, vectors, pages, cached = self._cached_document(
                    stored.path, display_title, self.state["embedding_model"]
                )
                new_state = self._extend_index(self.state, chunks, vectors, pages)
                document_id = register_uploaded_document(
                    stored.path, display_title, chunks, pages
                )
                self.state = new_state
                return {
                    "document_id": document_id,
                    "title": display_title,
                    "page_count": pages,
                    "chunk_count": len(chunks),
                    "embedding_cache_hit": cached,
                }
            except Exception:
                # A failed import cannot leave a dangling unregistered PDF behind.
                if stored.created and not contains_document_hash(stored.sha256):
                    stored.path.unlink(missing_ok=True)
                raise

    def _retrieval_scope(self, paper_titles=None):
        """Return chunks and search indexes that refer to the same chunk positions."""
        chunks = self.state["chunks"]
        if paper_titles is None:
            return chunks, self.state["index"], self.state["bm25_index"]

        if not paper_titles:
            raise ValueError("Select at least one paper")

        selected = set(paper_titles)
        available = {chunk["paper_title"] for chunk in chunks}
        unknown = selected - available
        if unknown:
            raise ValueError(f"Unknown papers: {', '.join(sorted(unknown))}")

        key = tuple(sorted(selected))
        cache = self.state.setdefault("scope_cache", {})
        if key not in cache:
            positions = [
                index for index, chunk in enumerate(chunks)
                if chunk["paper_title"] in selected
            ]
            scoped_chunks = [chunks[index] for index in positions]
            scoped_embeddings = self.state["embeddings"][positions]
            scoped_faiss = build_search_index(scoped_embeddings)
            scoped_bm25 = build_bm25_index(scoped_chunks)
            cache[key] = (scoped_chunks, scoped_faiss, scoped_bm25)

        return cache[key]

    def search(self, question, paper_titles=None, search_mode="hybrid"):
        if not self.ready():
            self.build_sample_index()

        with self._lock:
            chunks, index, bm25_index = self._retrieval_scope(paper_titles)
            embedding_model = self.state["embedding_model"]
            reranker = self.state["reranker"]

        if search_mode == "semantic":
            retrieved = search_chunks(
                query=question,
                chunks=chunks,
                model=embedding_model,
                index=index,
                top_k=10,
            )
        else:
            retrieved = rrf_hybrid_search_chunks(
                query=question,
                chunks=chunks,
                semantic_model=embedding_model,
                semantic_index=index,
                bm25_index=bm25_index,
                top_k=10,
            )

        reranked = rerank_chunks(
            query=question,
            chunks=retrieved,
            reranker=reranker,
            top_k=5,
        )

        answer = answer_from_evidence(
            query=question,
            chunks=reranked,
            min_score=1.0,
            max_chunks=3,
        )

        answer["evidence_strength"] = evidence_strength(reranked)
        answer["retrieved_candidates"] = reranked

        return answer