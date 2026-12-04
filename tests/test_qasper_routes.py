"""API boundary tests: no transformer downloads or GPU needed."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import qasper_routes
from src.qasper_pilot import build_corpus, save_corpus


def sample_row(key):
    return {
        "id": key, "title": f"Study {key}", "abstract": "The paper examines model evaluation.",
        "full_text": {"section_name": ["Results"],
                      "paragraphs": [["Accuracy and recall are evaluation metrics."]]},
        "qas": {"answers": [{"free_form_answer": "DO NOT INDEX"}]},
    }


def make_app(root):
    app = FastAPI()
    app.include_router(qasper_routes.create_qasper_router(root))
    return TestClient(app)


def test_missing_pilot_is_reported_without_loading_models(tmp_path, monkeypatch):
    monkeypatch.setattr(qasper_routes, "load_or_build_index", lambda _root: (_ for _ in ()).throw(AssertionError("loaded models")))
    with make_app(tmp_path) as client:
        response = client.get("/api/qasper/status")
        assert response.status_code == 200
        assert response.json()["ready"] is False
        assert client.get("/api/qasper/papers").status_code == 503
        assert client.post("/api/qasper/search", json={"question": "Question"}).status_code == 503


def test_paper_listing_and_status_do_not_load_model(tmp_path, monkeypatch):
    corpus = build_corpus([sample_row("a"), sample_row("b")], 2)
    save_corpus(corpus, tmp_path)
    monkeypatch.setattr(qasper_routes, "load_or_build_index", lambda _root: (_ for _ in ()).throw(AssertionError("loaded models")))
    with make_app(tmp_path) as client:
        state = client.get("/api/qasper/status").json()
        assert state["ready"] is True
        assert state["paper_count"] == 2
        assert state["index_prepared"] is False
        papers = client.get("/api/qasper/papers").json()
        assert [p["paper_id"] for p in papers["papers"]] == ["a", "b"]
        assert "qas" not in str(papers)


def test_qasper_search_passes_exact_scope_and_reuses_loaded_bundle(tmp_path, monkeypatch):
    corpus = build_corpus([sample_row("a"), sample_row("b")], 2)
    save_corpus(corpus, tmp_path)
    calls = {"loads": 0, "searches": []}
    bundle = (corpus, "index", "vectors", "model", True)

    def load(root):
        assert root == tmp_path
        calls["loads"] += 1
        return bundle

    def query(question, root, *, mode, top_k, paper_id, rerank, loaded_bundle):
        assert loaded_bundle is bundle
        calls["searches"].append((question, mode, top_k, paper_id, rerank))
        return {"query": question, "results": [{
            "paper_id": "b", "paper_title": "Study b", "section_name": "Results",
            "paragraph_index": 1, "citation": "Study b — Results, paragraph 1",
            "text": "Accuracy and recall are evaluation metrics.",
        }]}

    monkeypatch.setattr(qasper_routes, "load_or_build_index", load)
    monkeypatch.setattr(qasper_routes, "query_pilot", query)
    with make_app(tmp_path) as client:
        for _ in range(2):
            response = client.post("/api/qasper/search", json={
                "question": " Evaluation metrics? ", "search_mode": "semantic",
                "paper_id": "b", "rerank": True, "top_k": 2,
            })
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["task"] == "passage_retrieval"
            assert result["source_format"] == "section_paragraph"
            assert "page_number" not in str(result)
        assert calls["loads"] == 1
        assert calls["searches"] == [
            ("Evaluation metrics?", "semantic", 2, "b", True),
            ("Evaluation metrics?", "semantic", 2, "b", True),
        ]


def test_bad_requests_rejected_before_search(tmp_path, monkeypatch):
    save_corpus(build_corpus([sample_row("a")], 1), tmp_path)
    monkeypatch.setattr(qasper_routes, "load_or_build_index", lambda root: ("a", "b", "c", "d", True))
    with make_app(tmp_path) as client:
        for payload in [
            {"question": ""}, {"question": "   "},
            {"question": "X" * 501}, {"question": "Hello", "top_k": 21},
            {"question": "Hello", "search_mode": "invalid"},
            {"question": "Hello", "paper_id": ""},
        ]:
            assert client.post("/api/qasper/search", json=payload).status_code == 422


def test_unknown_scope_returns_not_found(tmp_path, monkeypatch):
    save_corpus(build_corpus([sample_row("a")], 1), tmp_path)
    monkeypatch.setattr(qasper_routes, "load_or_build_index", lambda root: ("a", "b", "c", "d", True))
    def missing(*args, **kwargs):
        raise ValueError("Unknown QASPER paper ID: missing")
    monkeypatch.setattr(qasper_routes, "query_pilot", missing)
    with make_app(tmp_path) as client:
        response = client.post("/api/qasper/search", json={"question": "Hello", "paper_id": "missing"})
        assert response.status_code == 404
