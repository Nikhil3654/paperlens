"""Pure offline end-to-end integration tests: no GPU, downloads or paid APIs."""

import json

import pytest

from scripts import claim_verifier as cli
from src.claim_verifier import aggregate_verdict, scifact_predictions, verify_claims

CORPUS = [
    {"doc_id": 11, "title": "Positive study", "abstract": [
        "Treatment reduces symptoms.", "Trial randomized 40 patients.", "No serious adverse events."]},
    {"doc_id": 12, "title": "Negative study", "abstract": [
        "Treatment did not reduce symptoms.", "A different randomized trial."]},
    {"doc_id": 13, "title": "Irrelevant study", "abstract": [
        "The telescope observed distant stars."]},
]
CLAIMS = [
    {"id": 1, "claim": "Treatment reduces symptoms.", "evidence": {"99": [{"sentences": [99], "label": "SUPPORT"}]}},
    {"id": 2, "claim": "No clear trial evidence exists.", "evidence": {}},
]
RANKINGS = {1: [11, 12, 13], 2: [13, 12, 11]}

ENTAIL = {"entailment": 0.92, "neutral": 0.05, "contradiction": 0.03}
CONTRA = {"entailment": 0.04, "neutral": 0.05, "contradiction": 0.91}
NEUTRAL = {"entailment": 0.05, "neutral": 0.9, "contradiction": 0.05}


class DummyVerifier:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def predict(self, pairs, batch_size):
        self.calls.extend(pairs)
        assert batch_size > 0
        assert len(pairs) == len(self.results)
        return self.results


class DummyRanker:
    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size):
        assert batch_size > 0
        self.calls.extend(pairs)
        return [3.0 if "symptoms" in sentence else 1.0 for _, sentence in pairs]


def test_end_to_end_conflict_and_neutral_abstention():
    verifier = DummyVerifier([ENTAIL, CONTRA, NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL])
    ranker = DummyRanker()
    results = verify_claims(CORPUS, CLAIMS, RANKINGS, verifier, ranker,
                            top_documents=3, citation_sentences=2, evidence_policy="all")
    assert len(results) == 2
    assert results[0]["verdict"] == "CONFLICTING"
    assert results[1]["verdict"] == "INSUFFICIENT"
    assert len(results[0]["sources"]) == 2
    assert results[1]["sources"] == []
    assert len(ranker.calls) == 5  # 3 sentences in doc 11, 2 in doc 12
    assert "Trial randomized 40 patients." in verifier.calls[0][0]
    assert verifier.calls[0][1] == CLAIMS[0]["claim"]
    assert results[0]["sources"][0]["evidence"][0]["text"] == "Treatment reduces symptoms."
    assert all(s["retrieval_rank"] in (1, 2) for s in results[0]["sources"])
    assert scifact_predictions(results) == [
        {"id": 1, "evidence": {
            "11": {"label": "SUPPORT", "sentences": [0, 1]},
            "12": {"label": "CONTRADICT", "sentences": [0, 1]},
        }},
        {"id": 2, "evidence": {}},
    ]


def test_no_gold_leakage_from_claim_data():
    verifier = DummyVerifier([ENTAIL, NEUTRAL])
    first = verify_claims(CORPUS, [CLAIMS[0]], RANKINGS, verifier,
                          ranker_method="lexical", top_documents=2, citation_sentences=1)
    edited = [{**CLAIMS[0], "evidence": {"11": [{"sentences": [2], "label": "CONTRADICT"}]}}]
    second = verify_claims(CORPUS, edited, RANKINGS, DummyVerifier([ENTAIL, NEUTRAL]),
                           ranker_method="lexical", top_documents=2, citation_sentences=1)
    assert first == second


def test_all_claims_including_unannotated_are_exported():
    results = verify_claims(CORPUS, CLAIMS, RANKINGS,
                            DummyVerifier([NEUTRAL] * 6),
                            ranker_method="lexical", top_documents=3)
    assert len(scifact_predictions(results)) == len(CLAIMS)
    assert all(row["evidence"] == {} for row in scifact_predictions(results))


def test_two_sentence_source_indexes_match_corpus():
    results = verify_claims(CORPUS, [CLAIMS[0]], RANKINGS,
                            DummyVerifier([ENTAIL]),
                            ranker_method="lexical", top_documents=1, citation_sentences=3)
    source = results[0]["sources"][0]
    assert source["sentence_ids"] == [0, 1, 2]
    assert [c["text"] for c in source["evidence"]] == CORPUS[0]["abstract"]


@pytest.mark.parametrize("result", [
    {"entailment": float("nan"), "neutral": 0.2, "contradiction": 0.1},
    {"entailment": -0.1, "neutral": 0.2, "contradiction": 0.1},
    {"entailment": 0.5, "neutral": 0.2},
])
def test_reject_bad_nli_scores(result):
    with pytest.raises(ValueError):
        verify_claims(CORPUS, [CLAIMS[0]], RANKINGS, DummyVerifier([result]),
                      ranker_method="lexical", top_documents=1)


def test_missing_and_duplicate_retrieval_ids_rejected():
    with pytest.raises(ValueError, match="Missing retrieved"):
        verify_claims(CORPUS, [CLAIMS[0]], {}, DummyVerifier([ENTAIL]),
                      ranker_method="lexical")
    with pytest.raises(ValueError, match="Duplicate retrieved"):
        verify_claims(CORPUS, [CLAIMS[0]], {1: [11, 11]}, DummyVerifier([ENTAIL]),
                      ranker_method="lexical")


def test_invalid_reranker_output_fails_closed():
    class BadRanker:
        def predict(self, pairs, batch_size):
            return [1.0] * (len(pairs) - 1)

    with pytest.raises(ValueError, match="wrong number"):
        verify_claims(CORPUS, [CLAIMS[0]], RANKINGS, DummyVerifier([ENTAIL]),
                      sentence_ranker=BadRanker(), top_documents=1)


def test_aggregate_conflicts():
    assert aggregate_verdict(["SUPPORT", "CONTRADICT"]) == "CONFLICTING"
    assert aggregate_verdict([]) == "INSUFFICIENT"
    assert aggregate_verdict(["INSUFFICIENT", "SUPPORT"]) == "SUPPORT"
    with pytest.raises(ValueError):
        aggregate_verdict(["UNKNOWN"])


def test_cli_offline_smoke(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in CORPUS))
    (data / "claims_train.jsonl").write_text("".join(json.dumps(c) + "\n" for c in CLAIMS))
    monkeypatch.setattr(cli, "retrieve_dense", lambda corpus, claims, cache: RANKINGS)

    class OfflineNLI:
        def __init__(self, name):
            self.device = "cpu"
            self.model = type("Model", (), {"config": type("Config", (), {"_commit_hash": "mock"})()})()

        def predict(self, pairs, batch_size):
            return [NEUTRAL] * len(pairs)

    monkeypatch.setattr(cli, "NliVerifier", OfflineNLI)
    monkeypatch.setattr(cli, "git_sha", lambda: "mock-sha")
    output = tmp_path / "results"
    assert cli.main(["--data", str(data), "--output", str(output),
                     "--sentence-ranker", "lexical"]) == 0
    preds = [json.loads(x) for x in (output / "predictions.jsonl").read_text().splitlines()]
    assert [row["id"] for row in preds] == [1, 2]
    assert all(row["evidence"] == {} for row in preds)
    assert json.loads((output / "summary.json").read_text())["claims"] == 2
