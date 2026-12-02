"""Offline regression tests for policy fidelity and reproducible model loading."""
import json

import pytest

from src.claim_verifier import scifact_predictions, verify_claims
from src.model_versions import load_model_lock
from scripts import model_versions as lock_cli
from scripts import claim_verifier as pipeline_cli

CORPUS = [
    {"doc_id": 1, "title": "Neutral paper", "abstract": ["No link was observed."]},
    {"doc_id": 2, "title": "Supporting paper", "abstract": ["A link was observed."]},
    {"doc_id": 3, "title": "Contradicting paper", "abstract": ["A link was never observed."]},
]
CLAIM = [{"id": 4, "claim": "A link was observed.",
          "evidence": {"2": [{"label": "SUPPORT", "sentences": [0]}]}}]
NEUTRAL = {"entailment": .05, "neutral": .90, "contradiction": .05}
SUPPORT = {"entailment": .95, "neutral": .03, "contradiction": .02}
CONTRADICT = {"entailment": .01, "neutral": .03, "contradiction": .96}


class FakeNLI:
    def __init__(self, scores):
        self.scores = scores
    def predict(self, pairs, batch_size):
        assert len(pairs) == len(self.scores)
        return self.scores


def test_rank_two_never_promoted_when_rank_one_is_neutral():
    result = verify_claims(CORPUS, CLAIM, {4: [1, 2, 3]},
                           FakeNLI([NEUTRAL, SUPPORT, CONTRADICT]),
                           ranker_method="lexical")
    assert result[0]["sources"] == []
    assert result[0]["verdict"] == "INSUFFICIENT"
    assert scifact_predictions(result) == [{"id": 4, "evidence": {}}]


def test_rank_one_positive_survives_despite_opposite_rank_two():
    result = verify_claims(CORPUS, CLAIM, {4: [2, 3, 1]},
                           FakeNLI([SUPPORT, CONTRADICT, NEUTRAL]),
                           ranker_method="lexical")
    assert result[0]["verdict"] == "SUPPORT"
    assert [s["doc_id"] for s in result[0]["sources"]] == [2]
    assert result[0]["sources"][0]["retrieval_rank"] == 1
    assert scifact_predictions(result)[0]["evidence"]["2"]["label"] == "SUPPORT"


def test_all_evidence_is_explicit_diagnostic_only():
    result = verify_claims(CORPUS, CLAIM, {4: [2, 3, 1]},
                           FakeNLI([SUPPORT, CONTRADICT, NEUTRAL]),
                           ranker_method="lexical", evidence_policy="all")
    assert result[0]["verdict"] == "CONFLICTING"
    assert len(result[0]["sources"]) == 2


def test_reject_unrecognized_policy():
    with pytest.raises(ValueError, match="evidence_policy"):
        verify_claims(CORPUS, CLAIM, {4: [1, 2, 3]},
                      FakeNLI([NEUTRAL, SUPPORT, NEUTRAL]),
                      ranker_method="lexical", evidence_policy="auto")


def test_lock_contains_exact_names_and_shas(tmp_path):
    names = (pipeline_cli.EMBEDDING_MODEL, pipeline_cli.MODEL_NAME,
             pipeline_cli.RERANKER_MODEL)
    record = {"models": {key: {"name": name, "revision": str(i) * 40}
                         for i, (key, name) in enumerate(zip(
                             ("embedding", "verifier", "sentence_ranker"), names), 1)}}
    target = tmp_path / "lock.json"
    target.write_text(json.dumps(record))
    assert load_model_lock(target, *names) == {"embedding": "1" * 40,
                                               "verifier": "2" * 40,
                                               "sentence_ranker": "3" * 40}
    record["models"]["embedding"]["revision"] = "main"
    target.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="revision"):
        load_model_lock(target, *names)
    record["models"]["embedding"] = {"name": "unrelated-model", "revision": "a" * 40}
    target.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        load_model_lock(target, *names)


def test_model_lock_resolves_hub_shas_in_expected_shape(tmp_path):
    class Hub:
        def model_info(self, name):
            return type("Info", (), {"sha": "f" * 40})()
    record = lock_cli.make_lock(Hub())
    target = tmp_path / "lock.json"
    target.write_text(json.dumps(record))
    loaded = load_model_lock(target, pipeline_cli.EMBEDDING_MODEL,
                             pipeline_cli.MODEL_NAME, pipeline_cli.RERANKER_MODEL)
    assert len(loaded) == 3
    assert all(sha == "f" * 40 for sha in loaded.values())


def test_no_bm25_import_needed_for_dense_retrieval():
    # Regression: scripts.retrieval imports BM25 only inside the BM25 branch.
    import scripts.retrieval as retrieval
    assert callable(retrieval.dense_rankings)


def test_top1_matches_official_postprocessing_with_all_mode():
    from scripts.evaluate_pipeline import top1_predictions
    rankings = {4: [2, 3, 1]}
    scores = [SUPPORT, CONTRADICT, NEUTRAL]
    original = verify_claims(CORPUS, CLAIM, rankings, FakeNLI(scores),
                             ranker_method="lexical", evidence_policy="all")
    actual = verify_claims(CORPUS, CLAIM, rankings, FakeNLI(scores),
                           ranker_method="lexical", evidence_policy="top1")
    assert scifact_predictions(actual) == top1_predictions(
        original, scifact_predictions(original))


def test_locked_cli_records_revisions_and_top1(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    for name, records in (("corpus.jsonl", CORPUS), ("claims_train.jsonl", CLAIM)):
        (data / name).write_text("".join(json.dumps(row) + "\n" for row in records))
    lock = tmp_path / "model_revisions.json"
    versions = {"embedding": "a" * 40, "verifier": "b" * 40,
                "sentence_ranker": "c" * 40}
    names = {"embedding": pipeline_cli.EMBEDDING_MODEL,
             "verifier": pipeline_cli.MODEL_NAME,
             "sentence_ranker": pipeline_cli.RERANKER_MODEL}
    lock.write_text(json.dumps({"models": {key: {"name": names[key], "revision": val}
                                          for key, val in versions.items()}}))

    def fake_retrieve(corpus, claims, cache, revision):
        assert revision == versions["embedding"]
        return {4: [1, 2, 3]}
    monkeypatch.setattr(pipeline_cli, "retrieve_dense", fake_retrieve)

    class FakePinned:
        device = "cpu"
        def __init__(self, name, revision):
            assert name == names["verifier"] and revision == versions["verifier"]
            self.model = type("Model", (), {"config": type("Config", (), {"_commit_hash": revision})()})()
        def predict(self, pairs, batch_size):
            return [NEUTRAL, SUPPORT, CONTRADICT]

    monkeypatch.setattr(pipeline_cli, "NliVerifier", FakePinned)
    monkeypatch.setattr(pipeline_cli, "git_sha", lambda: "fake-git-sha")
    output = tmp_path / "output"
    assert pipeline_cli.main(["--data", str(data), "--model-lock", str(lock),
                              "--sentence-ranker", "lexical", "--output", str(output)]) == 0
    assert json.loads((output / "predictions.jsonl").read_text())["evidence"] == {}
    report = json.loads((output / "summary.json").read_text())
    assert report["models_locked"] is True
    assert report["model_revisions"] == versions
    assert report["evidence_policy"] == "top1"


def test_dev_without_model_lock_rejected():
    with pytest.raises(SystemExit) as exc:
        pipeline_cli.main(["--split", "dev"])
    assert exc.value.code == 2
