"""Regression tests for paper-filtered PDF search index alignment."""

import numpy as np
import pytest

from api import paper_service as module


class FakeIndex:
    def __init__(self, count):
        self.ntotal = count


class FakeBM25:
    def __init__(self, count):
        self.doc_len = [1] * count


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_filtered_search_uses_matching_indexes(monkeypatch, mode):
    service = module.PaperLensService()
    chunks = [
        {"paper_title": "BERT", "text": "masked language models"},
        {"paper_title": "LoRA", "text": "low rank adapters"},
        {"paper_title": "BERT", "text": "next sentence prediction"},
    ]
    service.state = {
        "chunks": chunks,
        "embeddings": np.ones((3, 4), dtype=np.float32),
        "index": FakeIndex(3),
        "bm25_index": FakeBM25(3),
        "embedding_model": object(),
        "reranker": object(),
    }
    builds = []

    def build_index(embeddings):
        builds.append(len(embeddings))
        return FakeIndex(len(embeddings))

    monkeypatch.setattr(module, "build_search_index", build_index)
    monkeypatch.setattr(module, "build_bm25_index", lambda selected: FakeBM25(len(selected)))

    def check_search(**kwargs):
        current = kwargs["chunks"]
        vector_index = kwargs.get("index", kwargs.get("semantic_index"))
        assert len(current) == vector_index.ntotal == 2
        assert {item["paper_title"] for item in current} == {"BERT"}
        if mode == "hybrid":
            assert len(kwargs["bm25_index"].doc_len) == len(current)
        return list(current)

    monkeypatch.setattr(module, "search_chunks", check_search)
    monkeypatch.setattr(module, "rrf_hybrid_search_chunks", check_search)
    monkeypatch.setattr(module, "rerank_chunks", lambda **kw: kw["chunks"])
    monkeypatch.setattr(module, "answer_from_evidence", lambda **kw: {"answer": "ok"})
    monkeypatch.setattr(module, "evidence_strength", lambda selected: "strong")

    assert service.search("masked language modeling", ["BERT"], mode)["answer"] == "ok"
    assert service.search("masked language modeling", ["BERT"], mode)["answer"] == "ok"
    assert builds == [2], "Scoped index should be cached rather than rebuilt"


def test_unknown_paper_rejected():
    service = module.PaperLensService()
    service.state = {
        "chunks": [{"paper_title": "BERT", "text": "some text"}],
        "index": FakeIndex(1),
        "bm25_index": FakeBM25(1),
    }
    with pytest.raises(ValueError, match="Unknown papers"):
        service._retrieval_scope(["Unknown Paper"])
