"""FastAPI and orchestration tests without downloading models or dataset."""

from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.verification_routes import router
from api.verification_service import (
    ScientificVerificationService,
    get_verification_service,
)


class DummyService:
    def __init__(self, *, ready=True):
        self.claims = []
        self.ready = ready

    def status(self):
        return {"configured": self.ready, "loaded": False,
                "corpus": "SciFact scientific abstracts", "evidence_policy": "top1",
                "scores_calibrated": False}

    def verify(self, claim):
        self.claims.append(claim)
        return {
            "claim": claim.strip(), "verdict": "SUPPORT", "documents_checked": 3,
            "sources": [{
                "doc_id": 123, "title": "Scientific paper", "retrieval_rank": 1,
                "verdict": "SUPPORT", "nli_score_uncalibrated": 0.8,
                "nli_probabilities": {"entailment": .8, "neutral": .1, "contradiction": .1},
                "sentence_ids": [1], "evidence": [{"sentence_id": 1, "text": "Full original sentence."}],
            }],
            "interpretation": "Model predictions for the searched corpus; not established scientific truth.",
            "corpus": "SciFact scientific abstracts", "scores_calibrated": False,
        }


def make_client(service):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_verification_service] = lambda: service
    return TestClient(app)


def test_api_is_lazy_and_reports_status():
    service = DummyService()
    client = make_client(service)
    resp = client.get("/api/verify/status")
    assert resp.status_code == 200
    assert resp.json()["loaded"] is False
    assert service.claims == []


def test_returns_document_and_sentence_citations():
    service = DummyService()
    client = make_client(service)
    resp = client.post("/api/verify", json={"claim": "  Treatment reduces symptoms.  "})
    assert resp.status_code == 200
    assert resp.json()["verdict"] == "SUPPORT"
    assert resp.json()["sources"][0]["evidence"][0] == {
        "sentence_id": 1, "text": "Full original sentence."
    }
    assert service.claims == ["  Treatment reduces symptoms.  "]
    assert resp.json()["scores_calibrated"] is False


def test_rejects_empty_or_oversized_claim_without_models():
    service = DummyService()
    client = make_client(service)
    for claim in ("  ", "a" * 1001):
        assert client.post("/api/verify", json={"claim": claim}).status_code == 422
    assert service.claims == []


def test_missing_corpus_does_not_trigger_download(tmp_path):
    service = ScientificVerificationService(tmp_path / "absent", tmp_path / "lock.json", tmp_path / "cache")
    client = make_client(service)
    assert client.get("/api/verify/status").json()["configured"] is False
    response = client.post("/api/verify", json={"claim": "Scientific claim example"})
    assert response.status_code == 503
    assert not (tmp_path / "cache").exists()


class FakeEncoder:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] for _ in texts], dtype="float32")


class FakeVerifier:
    def __init__(self, labels):
        self.labels = labels

    def predict(self, pairs, batch_size=8):
        assert len(pairs) == len(self.labels)
        return [{"entailment": 0.91, "neutral": 0.05, "contradiction": 0.04}
                if label == "SUPPORT" else
                {"entailment": 0.05, "neutral": 0.91, "contradiction": 0.04}
                for label in self.labels]


class FakeRanker:
    def predict(self, pairs, batch_size=16):
        return [float(i) for i, _ in enumerate(pairs)]


def initialized_service(tmp_path, labels):
    service = ScientificVerificationService(tmp_path, tmp_path / "lock", tmp_path / "cache")
    service._loaded = True
    service._corpus = [
        {"doc_id": 10, "title": "First", "abstract": ["First sentence.", "Second sentence."]},
        {"doc_id": 11, "title": "Second", "abstract": ["Different evidence."]},
        {"doc_id": 12, "title": "Third", "abstract": ["Other evidence."]},
    ]
    service._document_ids = [10, 11, 12]
    service._vectors = np.asarray([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype="float32")
    service._encoder = FakeEncoder()
    service._verifier = FakeVerifier(labels)
    service._ranker = FakeRanker()
    return service


def test_rank_two_is_not_promoted_when_rank_one_is_neutral(tmp_path):
    service = initialized_service(tmp_path, ["INSUFFICIENT", "SUPPORT", "SUPPORT"])
    result = service.verify("Example scientific claim")
    assert result["verdict"] == "INSUFFICIENT"
    assert result["sources"] == []
    assert result["documents_checked"] == 3


def test_top_one_positive_returns_exact_source_text(tmp_path):
    service = initialized_service(tmp_path, ["SUPPORT", "SUPPORT", "SUPPORT"])
    result = service.verify("Example scientific claim")
    assert result["verdict"] == "SUPPORT"
    assert len(result["sources"]) == 1
    assert result["sources"][0]["doc_id"] == 10
    assert result["sources"][0]["evidence"] == [
        {"sentence_id": 0, "text": "First sentence."},
        {"sentence_id": 1, "text": "Second sentence."},
    ]
    assert "claim_id" not in result


def test_model_error_returns_service_unavailable():
    class MissingModels(DummyService):
        def verify(self, claim):
            raise ImportError("Missing transformers")

    response = make_client(MissingModels()).post(
        "/api/verify", json={"claim": "Scientific testing claim"}
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Verification models are unavailable"
