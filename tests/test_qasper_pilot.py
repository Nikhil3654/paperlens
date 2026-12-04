import json

import numpy as np
import pytest

from src.qasper_pilot import (
    build_corpus, load_corpus, read_local_rows, save_corpus,
)
from src.qasper_search import index_key, select_papers


def row(id_, full_text=None):
    return {
        "id": id_, "title": f"Paper {id_}", "abstract": "abstract word one two",
        "full_text": full_text or {"section_name": ["Introduction", "Methods"],
                                  "paragraphs": [["first paragraph with evidence", "another passage"],
                                                 ["methodology and experimental setup"]]},
        "qas": {"question": ["What is the reference answer?"],
                "answers": [{"answer": [{"free_form_answer": "SECRET GOLD ANSWER"}]}]},
    }


def test_structured_train_only_and_no_gold(tmp_path):
    corpus = build_corpus([row("paper-b"), row("paper-a")], limit=2)
    assert [p["paper_id"] for p in corpus["papers"]] == ["paper-a", "paper-b"]
    assert corpus["split"] == "train"
    assert corpus["chunks"]
    assert "SECRET GOLD ANSWER" not in json.dumps(corpus)
    manifest = save_corpus(corpus, tmp_path)
    restored, restored_manifest = load_corpus(tmp_path)
    assert restored == corpus
    assert restored_manifest == manifest
    assert manifest["papers"] == 2
    assert manifest["paragraphs"] >= 8


def test_list_of_sections_schema():
    ft = [{"section_name": "Results", "paragraphs": ["result text"]}]
    corpus = build_corpus([row("paper", ft)], limit=1)
    assert any(c["section_name"] == "Results" and c["paragraph_index"] == 1
               for c in corpus["chunks"])
    assert not any("page_number" in c for c in corpus["chunks"])


def test_hash_and_stable_citation_ids():
    records = [row("b"), row("a")]
    a = build_corpus(records, limit=2)
    b = build_corpus(list(reversed(records)), limit=2)
    assert a == b
    ids = [x["chunk_id"] for x in a["chunks"]]
    assert len(ids) == len(set(ids))
    assert all(x["paragraph_id"] in {p["paragraph_id"] for p in a["paragraphs"]}
               for x in a["chunks"])


def test_overlapping_paragraph_keeps_traceability():
    very_long = " ".join(f"word{i}" for i in range(600))
    corpus = build_corpus([row("id", [{"section_name": "Long", "paragraphs": [very_long]}])], limit=1)
    long_chunks = [c for c in corpus["chunks"] if c["section_name"] == "Long"]
    assert len(long_chunks) > 2
    assert len({c["paragraph_id"] for c in long_chunks}) == 1


def test_reject_bad_schema_and_duplicate_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        build_corpus([row("x"), row("x")], limit=1)
    with pytest.raises(ValueError, match="Malformed"):
        build_corpus([row("x", {"section_name": ["only"], "paragraphs": []})], 1)
    with pytest.raises(ValueError, match="available"):
        build_corpus([row("x")], 2)
    with pytest.raises(ValueError, match="limit"):
        build_corpus([row("x")], 0)


def test_checksum_detects_tamper(tmp_path):
    save_corpus(build_corpus([row("x")], 1), tmp_path)
    p = tmp_path / "corpus.json"
    p.write_text(p.read_text().replace("Paper x", "Paper y"), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_corpus(tmp_path)


def test_local_file_map_and_jsonl(tmp_path):
    f = tmp_path / "records.json"
    f.write_text(json.dumps({"one": {"title": "One", "abstract": "Test", "full_text": []}}))
    assert read_local_rows(f)[0]["id"] == "one"
    jl = tmp_path / "records.jsonl"
    jl.write_text(json.dumps(row("x")) + "\n")
    assert read_local_rows(jl)[0]["id"] == "x"


def test_scoped_vectors_aligned():
    chunks = [{"paper_id": "a"}, {"paper_id": "b"}, {"paper_id": "a"}]
    vectors = np.arange(12, dtype=np.float32).reshape(3, 4)
    filtered_chunks, filtered_vectors = select_papers(chunks, vectors, "a")
    assert len(filtered_chunks) == 2
    assert filtered_vectors.tolist() == [vectors[0].tolist(), vectors[2].tolist()]
    with pytest.raises(ValueError, match="Unknown"):
        select_papers(chunks, vectors, "z")
    assert index_key("checksum") == index_key("checksum")
    assert index_key("different") != index_key("checksum")


def test_index_cache_reuses_embeddings(tmp_path, monkeypatch):
    """Offline cache test: verify index/vector consistency without model downloads."""
    import sys
    import types
    from src.qasper_search import load_or_build_index

    save_corpus(build_corpus([row("a")], 1), tmp_path)
    calls = {"embeddings": 0, "models": 0}

    class FakeIndex:
        def __init__(self, vectors):
            self.ntotal, self.d = vectors.shape

    fake_faiss = types.ModuleType("faiss")

    def write_index(index, path):
        from pathlib import Path
        Path(path).write_text(json.dumps({"n": index.ntotal, "d": index.d}))

    def read_index(path):
        record = json.loads(open(path).read())
        return FakeIndex(np.zeros((record["n"], record["d"]), dtype=np.float32))

    fake_faiss.read_index = read_index
    fake_faiss.write_index = write_index
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    fake_search = types.ModuleType("src.search_index")

    def encode(texts, model):
        calls["embeddings"] += 1
        return np.ones((len(texts), 4), dtype=np.float32)

    def load_model(name):
        calls["models"] += 1
        return object()

    fake_search.embed_texts = encode
    fake_search.load_embedding_model = load_model
    fake_search.build_search_index = FakeIndex
    monkeypatch.setitem(sys.modules, "src.search_index", fake_search)

    corpus, index, vectors, model, hit = load_or_build_index(tmp_path)
    assert not hit and index.ntotal == len(corpus["chunks"])
    _, second_index, second_vectors, _, hit = load_or_build_index(tmp_path)
    assert hit and second_index.ntotal == len(corpus["chunks"])
    assert (vectors == second_vectors).all()
    assert calls["embeddings"] == 1

    # A corrupt vector cache must be rejected rather than deserialised unchecked.
    index_dirs = list((tmp_path / "indexes").iterdir())
    (index_dirs[0] / "embeddings.npy").write_bytes(b"bad")
    _, _, _, _, hit = load_or_build_index(tmp_path)
    assert not hit and calls["embeddings"] == 2


def test_query_preserves_section_citations_and_scope(tmp_path, monkeypatch):
    import sys
    import types
    from src import qasper_search

    corpus = build_corpus([row("a"), row("b")], limit=2)
    vectors = np.ones((len(corpus["chunks"]), 4), dtype=np.float32)
    class FakeIndex:
        def __init__(self, vec):
            self.ntotal = len(vec)
    fake_search = types.ModuleType("src.search_index")
    fake_search.build_search_index = FakeIndex

    def fake_semantic(query, chunks, model, index, top_k):
        assert len(chunks) == index.ntotal
        return [{**c, "search_score": 0.5} for c in chunks[:top_k]]

    fake_search.search_chunks = fake_semantic
    fake_hybrid = types.ModuleType("src.hybrid_search")
    fake_hybrid.build_bm25_index = lambda chunks: len(chunks)

    def fake_rrf(query, chunks, semantic_model, semantic_index, bm25_index, top_k):
        assert len(chunks) == semantic_index.ntotal == bm25_index
        return [{**c, "rrf_score": 0.03} for c in chunks[:top_k]]

    fake_hybrid.rrf_hybrid_search_chunks = fake_rrf
    monkeypatch.setitem(sys.modules, "src.search_index", fake_search)
    monkeypatch.setitem(sys.modules, "src.hybrid_search", fake_hybrid)
    monkeypatch.setattr(qasper_search, "load_or_build_index", lambda root: (
        corpus, FakeIndex(vectors), vectors, object(), True))
    result = qasper_search.query_pilot("What methods are discussed?", root=tmp_path,
                                       mode="hybrid", paper_id="b", top_k=3)
    assert len(result["results"]) == 3
    assert all(r["paper_id"] == "b" for r in result["results"])
    assert all("paragraph" in r["citation"] for r in result["results"])
    assert all("page_number" not in r for r in result["results"])
    assert result["index_cache_hit"] is True
