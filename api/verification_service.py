"""Lazy, revision-pinned SciFact verification for the local PaperLens API.

Only SciFact abstracts are searched; this does NOT verify arbitrary uploaded PDFs.
The retrieval calculation intentionally follows scripts.retrieval.dense_rankings.
Models and the corpus embedding matrix are retained across HTTP requests.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path

from src.claim_verifier import verify_claims
from src.model_versions import load_model_lock
from src.scifact import read_jsonl
from src.verification import MODEL_NAME, NliVerifier

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class VerificationUnavailable(RuntimeError):
    """The verifier cannot be used until its data/models are configured."""


class ScientificVerificationService:
    def __init__(self, data_dir: Path, model_lock: Path, cache_dir: Path):
        self.data_dir = Path(data_dir)
        self.model_lock = Path(model_lock)
        self.cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        self._loaded = False

    def status(self) -> dict:
        return {
            "configured": (self.data_dir / "corpus.jsonl").is_file() and self.model_lock.is_file(),
            "loaded": self._loaded,
            "corpus": "SciFact scientific abstracts",
            "evidence_policy": "top1",
            "scores_calibrated": False,
        }

    def _initialize(self) -> None:
        """Called under the service lock, never at API import/startup."""
        corpus_file = self.data_dir / "corpus.jsonl"
        if not corpus_file.is_file() or not self.model_lock.is_file():
            raise VerificationUnavailable(
                "SciFact corpus or model lock is missing. See docs/verification_api.md."
            )
        revisions = load_model_lock(self.model_lock, EMBEDDING_MODEL, MODEL_NAME, RANKER_MODEL)
        from sentence_transformers import CrossEncoder, SentenceTransformer
        import numpy as np

        corpus = list(read_jsonl(corpus_file))
        documents = sorted(corpus, key=lambda doc: doc["doc_id"])
        if not documents:
            raise VerificationUnavailable("SciFact corpus is empty")
        ids = [doc["doc_id"] for doc in documents]
        texts = [doc["title"] + " " + " ".join(doc["abstract"]) for doc in documents]
        # Exact keying/normalization as scripts.retrieval.dense_rankings.
        fingerprint = hashlib.sha256(json.dumps(
            {"model": EMBEDDING_MODEL, "revision": revisions["embedding"],
             "ids": ids, "texts": texts},
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()[:20]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"embeddings_{fingerprint}.npy"
        encoder = SentenceTransformer(EMBEDDING_MODEL, revision=revisions["embedding"])
        if cache_file.is_file():
            vectors = np.load(cache_file, allow_pickle=False)
        else:
            vectors = encoder.encode(
                texts, batch_size=32, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            ).astype("float32")
            np.save(cache_file, vectors)
        if vectors.ndim != 2 or vectors.shape[0] != len(documents):
            raise VerificationUnavailable("Corpus embedding cache shape is invalid")
        verifier = NliVerifier(MODEL_NAME, revision=revisions["verifier"])
        ranker = CrossEncoder(RANKER_MODEL, max_length=256,
                              revision=revisions["sentence_ranker"])
        # Publish state only once every dependency has loaded successfully.
        self._corpus = corpus
        self._document_ids = ids
        self._vectors = vectors
        self._encoder = encoder
        self._verifier = verifier
        self._ranker = ranker
        self._revisions = revisions
        self._loaded = True

    def verify(self, claim: str) -> dict:
        if not isinstance(claim, str) or not 3 <= len(claim.strip()) <= 1000:
            raise ValueError("Claim must contain 3–1000 characters")
        claim = claim.strip()
        # One lock covers initialization and GPU inference; concurrent requests
        # cannot instantiate duplicate models or exhaust memory independently.
        with self._lock:
            if not self._loaded:
                self._initialize()
            import numpy as np
            query = self._encoder.encode(
                [claim], batch_size=1, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            )
            scores = np.asarray(query, dtype="float32") @ self._vectors.T
            ranked_positions = sorted(
                range(len(self._document_ids)),
                key=lambda idx: (-float(scores[0, idx]), self._document_ids[idx]),
            )[:100]
            doc_ids = [self._document_ids[idx] for idx in ranked_positions]
            results = verify_claims(
                self._corpus, [{"id": 0, "claim": claim}], {0: doc_ids},
                self._verifier, self._ranker,
                ranker_method="cross_encoder", top_documents=3,
                citation_sentences=3, evidence_policy="top1",
            )
            result = dict(results[0])
            result.pop("claim_id", None)  # 0 is only an internal temporary identifier.
            result["corpus"] = "SciFact scientific abstracts"
            result["scores_calibrated"] = False
            return result


@lru_cache(maxsize=1)
def get_verification_service() -> ScientificVerificationService:
    """Reuse the same models between requests within one API process."""
    return ScientificVerificationService(
        data_dir=Path(os.getenv("PAPERLENS_SCIFACT_DIR", "data/scifact")),
        model_lock=Path(os.getenv("PAPERLENS_MODEL_LOCK", "model_revisions.json")),
        cache_dir=Path(os.getenv("PAPERLENS_RETRIEVAL_CACHE", "artifacts/retrieval")),
    )
