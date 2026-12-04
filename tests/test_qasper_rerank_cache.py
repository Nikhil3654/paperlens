"""The QASPER evaluation must not reload MiniLM for every question."""
import sys
import types

import numpy as np

from src import qasper_search


def test_qasper_reranker_is_loaded_only_once(monkeypatch):
    loads = []
    dummy_model = object()
    fake_reranker = types.ModuleType("src.reranker")
    fake_reranker.load_reranker = lambda: loads.append(1) or dummy_model
    def fake_rerank(query, chunks, model, top_k):
        assert model is dummy_model
        return [{**chunk, "rerank_score": 1.0} for chunk in chunks[:top_k]]
    fake_reranker.rerank_chunks = fake_rerank
    monkeypatch.setitem(sys.modules, "src.reranker", fake_reranker)

    fake_search = types.ModuleType("src.search_index")
    fake_search.search_chunks = lambda query, chunks, model, index, top_k: chunks[:top_k]
    fake_search.build_search_index = lambda vectors: object()
    monkeypatch.setitem(sys.modules, "src.search_index", fake_search)
    fake_hybrid = types.ModuleType("src.hybrid_search")
    fake_hybrid.build_bm25_index = lambda chunks: None
    fake_hybrid.rrf_hybrid_search_chunks = lambda *args, **kwargs: []
    monkeypatch.setitem(sys.modules, "src.hybrid_search", fake_hybrid)

    corpus = {
        "papers": [{"paper_id": "p1"}],
        "chunks": [{
            "chunk_id": "c1", "paper_id": "p1", "paper_title": "Test paper",
            "section_name": "Methods", "paragraph_index": 1,
            "part_index": 1, "text": "Test paragraph"
        }],
    }
    bundle = (corpus, object(), np.array([[0.1, 0.2]], dtype=np.float32), object(), True)
    qasper_search._cached_qasper_reranker.cache_clear()
    try:
        for question in ["What was done?", "What was learned?"]:
            result = qasper_search.query_pilot(
                question, mode="semantic", rerank=True, loaded_bundle=bundle, top_k=1
            )
            assert len(result["results"]) == 1
            assert result["results"][0]["paper_id"] == "p1"
        assert len(loads) == 1
    finally:
        qasper_search._cached_qasper_reranker.cache_clear()
