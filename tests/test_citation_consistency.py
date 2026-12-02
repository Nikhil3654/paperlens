"""Citation checks are deterministic and do not require downloading models."""

import json

import pytest

from scripts import citation_consistency as cli
from src.citation_consistency import (
    check_citations, citation_tasks, diagnostic_counts, make_predictions,
)
from src.scifact import file_hash

CORPUS = [
    {"doc_id": 11, "title": "Trial", "abstract": ["A treatment reduced symptoms.", "The trial involved adults."]},
    {"doc_id": 12, "title": "Study", "abstract": ["No reduction in symptoms was observed."]},
]
RESULTS = [
    {"claim_id": 1, "claim": "The treatment reduces symptoms.", "sources": [
        {"doc_id": 11, "retrieval_rank": 1, "verdict": "SUPPORT", "sentence_ids": [0],
         "evidence": [{"sentence_id": 0, "text": CORPUS[0]["abstract"][0]}],
         "nli_score_uncalibrated": 0.9},
        {"doc_id": 12, "retrieval_rank": 2, "verdict": "CONTRADICT", "sentence_ids": [0],
         "evidence": [{"sentence_id": 0, "text": CORPUS[1]["abstract"][0]}],
         "nli_score_uncalibrated": 0.8},
    ]},
    {"claim_id": 2, "claim": "Stars are cold.", "sources": []},
    {"claim_id": 3, "claim": "The treatment reduces symptoms.", "sources": [
        {"doc_id": 12, "retrieval_rank": 1, "verdict": "CONTRADICT", "sentence_ids": [0],
         "evidence": [{"sentence_id": 0, "text": CORPUS[1]["abstract"][0]}],
         "nli_score_uncalibrated": 0.8},
    ]},
]
ENTAIL = {"entailment": .92, "neutral": .05, "contradiction": .03}
NEUTRAL = {"entailment": .08, "neutral": .88, "contradiction": .04}
CONTRA = {"entailment": .04, "neutral": .03, "contradiction": .93}


class FakeVerifier:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = []

    def predict(self, pairs, batch_size):
        assert batch_size > 0
        self.pairs.extend(pairs)
        return self.scores


def test_review_correct_premise_and_order():
    model = FakeVerifier([ENTAIL, NEUTRAL])
    reviews = check_citations(RESULTS, CORPUS, model)
    assert len(reviews) == 2
    assert model.pairs == [(CORPUS[0]["abstract"][0], RESULTS[0]["claim"]),
                           (CORPUS[1]["abstract"][0], RESULTS[2]["claim"])]
    assert [r["status"] for r in reviews] == ["agree", "neutral"]
    assert reviews[0]["citation_verdict"] == "SUPPORT"
    assert reviews[1]["citation_verdict"] == "INSUFFICIENT"


def test_strict_agreement_only_removes_rank_one_sources():
    reviews = check_citations(RESULTS, CORPUS, FakeVerifier([ENTAIL, NEUTRAL]))
    original, strict = make_predictions(RESULTS, reviews)
    assert original == [
        {"id": 1, "evidence": {"11": {"label": "SUPPORT", "sentences": [0]}}},
        {"id": 2, "evidence": {}},
        {"id": 3, "evidence": {"12": {"label": "CONTRADICT", "sentences": [0]}}},
    ]
    assert strict == [original[0], original[1], {"id": 3, "evidence": {}}]
    assert "12" not in strict[0]["evidence"]  # rank two never promoted


def test_reject_wrong_citation_text_and_invalid_offsets():
    changed = json.loads(json.dumps(RESULTS))
    changed[0]["sources"][0]["evidence"][0]["text"] = "Misquoted passage"
    with pytest.raises(ValueError, match="Citation text"):
        citation_tasks(changed, CORPUS)
    changed = json.loads(json.dumps(RESULTS))
    changed[0]["sources"][0]["sentence_ids"] = [2]
    with pytest.raises(ValueError, match="sentence IDs"):
        citation_tasks(changed, CORPUS)
    changed = json.loads(json.dumps(RESULTS))
    changed[0]["sources"][0]["sentence_ids"] = [0, 0]
    with pytest.raises(ValueError, match="sentence IDs"):
        citation_tasks(changed, CORPUS)


def test_reject_duplicate_rank_one_and_claim_ids():
    changed = json.loads(json.dumps(RESULTS))
    changed[0]["sources"][1]["retrieval_rank"] = 1
    with pytest.raises(ValueError, match="More than one"):
        citation_tasks(changed, CORPUS)
    with pytest.raises(ValueError, match="unique"):
        citation_tasks(RESULTS + [RESULTS[0]], CORPUS)


def test_bad_nli_predictions_fail_closed():
    with pytest.raises(ValueError, match="unexpected number"):
        check_citations(RESULTS, CORPUS, FakeVerifier([ENTAIL]))
    with pytest.raises(ValueError, match="NLI scores"):
        check_citations(RESULTS, CORPUS, FakeVerifier([{"entailment": 1.0}, NEUTRAL]))
    with pytest.raises(ValueError, match="positive"):
        check_citations(RESULTS, CORPUS, FakeVerifier([ENTAIL, NEUTRAL]), batch_size=0)


def test_reviews_must_match_predictions_exactly():
    reviews = check_citations(RESULTS, CORPUS, FakeVerifier([ENTAIL, NEUTRAL]))
    with pytest.raises(ValueError, match="match"):
        make_predictions(RESULTS, reviews[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        make_predictions(RESULTS, reviews + [reviews[0]])
    changed = json.loads(json.dumps(reviews))
    changed[0]["document_verdict"] = "CONTRADICT"
    with pytest.raises(ValueError, match="disagrees"):
        make_predictions(RESULTS, changed)


def test_opposite_is_not_agreement():
    reviews = check_citations(RESULTS, CORPUS, FakeVerifier([CONTRA, ENTAIL]))
    assert [r["status"] for r in reviews] == ["opposite", "opposite"]
    _, strict = make_predictions(RESULTS, reviews)
    assert all(not r["evidence"] for r in strict)


def test_diagnostics_dont_call_unannotated_false():
    claims = [
        {"id": 1, "claim": RESULTS[0]["claim"], "evidence": {"11": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "claim": RESULTS[1]["claim"], "evidence": {}},
        {"id": 3, "claim": RESULTS[2]["claim"], "evidence": {}},
    ]
    reviews = check_citations(RESULTS, CORPUS, FakeVerifier([ENTAIL, NEUTRAL]))
    counts = diagnostic_counts(reviews, claims)
    assert counts["rank_one_positive_sources_reviewed"] == 2
    assert counts["agreed"] == 1
    assert counts["unannotated_documents_rejected"] == 1
    assert counts["gold_matching_document_verdicts_rejected"] == 0


def test_cli_offline_smoke(tmp_path, monkeypatch):
    data, run, output = (tmp_path / part for part in ("data", "pipeline_train", "review"))
    data.mkdir()
    run.mkdir()
    claims = [
        {"id": 1, "claim": RESULTS[0]["claim"], "evidence": {"11": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "claim": RESULTS[1]["claim"], "evidence": {}},
        {"id": 3, "claim": RESULTS[2]["claim"], "evidence": {"12": [{"label": "CONTRADICT", "sentences": [0]}]}},
    ]
    def save_jsonl(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    save_jsonl(data / "corpus.jsonl", CORPUS)
    save_jsonl(data / "claims_train.jsonl", claims)
    save_jsonl(run / "results.jsonl", RESULTS)
    save_jsonl(run / "predictions.jsonl", [
        {"id": 1, "evidence": {
            "11": {"label": "SUPPORT", "sentences": [0]},
            "12": {"label": "CONTRADICT", "sentences": [0]}}},
        {"id": 2, "evidence": {}},
        {"id": 3, "evidence": {"12": {"label": "CONTRADICT", "sentences": [0]}}},
    ])
    (run / "summary.json").write_text(json.dumps({
        "split": "train", "partial_run": False, "claims": 3,
        "top_documents": 3, "citation_sentences": 3, "git_commit": "test-commit",
        "sha256": {"corpus": file_hash(data / "corpus.jsonl"),
                   "claims": file_hash(data / "claims_train.jsonl")},
    }), encoding="utf-8")
    evaluator = tmp_path / "eval.py"
    evaluator.write_text("# mock evaluator, replaced in test", encoding="utf-8")
    class MockNLI:
        device = "cpu"
        model = type("Model", (), {"config": type("Config", (), {"_commit_hash": "test-revision"})()})()
        def __init__(self, name, device=None):
            assert name == cli.MODEL_NAME
        def predict(self, pairs, batch_size):
            assert len(pairs) == 2
            return [ENTAIL, NEUTRAL]
    monkeypatch.setattr(cli, "NliVerifier", MockNLI)
    def fake_eval(evaluator_arg, label_path, pred_path, metric_path):
        assert evaluator_arg == evaluator
        is_agreement = "agreement" in pred_path.name
        result = {
            "abstract_rationalized_f1": .60 if is_agreement else .50,
            "sentence_label_f1": .31 if is_agreement else .30,
            "abstract_rationalized_recall": .45 if is_agreement else .50,
        }
        metric_path.write_text(json.dumps(result))
        return result
    monkeypatch.setattr(cli, "run_official", fake_eval)
    assert cli.main(["--data", str(data), "--run", str(run),
                     "--evaluator", str(evaluator), "--output", str(output)]) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["counts"]["rank_one_positive_sources_reviewed"] == 2
    assert report["provisional_choice"] == "agreement"
    rows = [json.loads(line) for line in (output / "agreement_predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert rows[-1]["evidence"] == {}
    assert (output / "citation_reviews.csv").is_file()
