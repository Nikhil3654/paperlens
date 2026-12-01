"""Offline tests: no checkpoint, network, GPU or SciFact download required."""

import csv
import json

import pytest

from scripts.verification import read_rankings, validate_retrieval_report
from src.verification import (
    gold_cases, has_complete_rationale, make_inputs, make_retrieved_inputs,
    make_rows, score_rows, select_sentence_ids,
)


CORPUS = [
    {"doc_id": 10, "title": "Alpha", "abstract": [
        "All animals were treated.", "The treatment increased survival.",
        "No increase was seen in the control group.",
    ]},
    {"doc_id": 20, "title": "Beta", "abstract": ["An unrelated study.", "No evidence about treatment."]},
]
CLAIMS = [
    {"id": 1, "claim": "The treatment increased survival.", "evidence": {
        "10": [{"label": "SUPPORT", "sentences": [0, 1]},
               {"label": "SUPPORT", "sentences": [1]}]
    }},
    {"id": 2, "claim": "The treatment never increased survival.", "evidence": {
        "10": [{"label": "CONTRADICT", "sentences": [1]}]
    }},
    {"id": 3, "claim": "This study says nothing about X.", "evidence": {}},
]


def test_oracle_uses_complete_shortest_rationale():
    cases = gold_cases(CORPUS, CLAIMS)
    assert len(cases) == 2
    assert cases[0]["oracle_ids"] == (1,)
    oracle = make_inputs(cases, "oracle")
    assert oracle[0]["premise"] == "The treatment increased survival."
    assert all(item["has_gold_rationale"] for item in oracle)


def test_no_unannotated_claims_are_treated_as_negative():
    cases = gold_cases(CORPUS, CLAIMS)
    assert {case["claim_id"] for case in cases} == {1, 2}


def test_lexical_selection_is_independent_of_gold_offsets():
    selected = select_sentence_ids("treatment increased survival", CORPUS[0]["abstract"], 1)
    assert selected == (1,)
    cases = gold_cases(CORPUS, CLAIMS)
    cases[0]["oracle_ids"] = (0,)
    assert make_inputs(cases, "selected", 1)[0]["sentence_ids"] == (1,)


def test_multi_sentence_rationales_must_be_complete():
    assert not has_complete_rationale((1,), [(0, 1)])
    assert has_complete_rationale((0, 1), [(0, 1)])
    assert has_complete_rationale((1,), [(0, 1), (1,)])


def test_retrieval_selects_first_document_without_gold_lookahead():
    tasks = make_retrieved_inputs(CORPUS, CLAIMS, {1: [20, 10], 2: [10, 20]})
    assert tasks[0]["case"]["doc_id"] == 20
    assert tasks[0]["case"]["gold_label"] is None
    assert not tasks[0]["known_gold_document"]
    assert tasks[1]["known_gold_document"]
    assert tasks[1]["case"]["gold_label"] == "CONTRADICT"


def test_wrong_prediction_or_abstention_lowers_f1():
    tasks = make_inputs(gold_cases(CORPUS, CLAIMS), "oracle")
    probs = [{"entailment": .9, "neutral": .05, "contradiction": .05},
             {"entailment": .1, "neutral": .8, "contradiction": .1}]
    rows = make_rows(tasks, probs, "oracle")
    summary = score_rows(rows, "oracle")
    assert summary["conditional_accuracy"] == .5
    assert summary["macro_f1_known_gold"] == .5
    assert summary["neutral_prediction_rate"] == .5
    assert summary["confusion"]["CONTRADICT"]["INSUFFICIENT"] == 1


def test_score_does_not_claim_unknown_docs_are_negative():
    tasks = make_retrieved_inputs(CORPUS, CLAIMS, {1: [20, 10], 2: [10, 20]})
    scores = [{"entailment": .05, "neutral": .9, "contradiction": .05},
              {"entailment": .01, "neutral": .04, "contradiction": .95}]
    result = score_rows(make_rows(tasks, scores, "retrieved_top1"), "retrieved_top1")
    assert result["known_gold_document_count"] == 1
    assert result["conditional_accuracy"] == 1
    assert result["correct_with_complete_rationale_rate"] == .5


def test_invalid_gold_annotations_are_rejected():
    incorrect = [{"id": 1, "claim": "Claim", "evidence": {
        "10": [{"label": "SUPPORT", "sentences": [999]}]}}]
    with pytest.raises(ValueError, match="Invalid sentence references"):
        gold_cases(CORPUS, incorrect)


def test_read_rankings_parses_json_without_eval(tmp_path):
    p = tmp_path / "details.csv"
    with p.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["claim_id", "retrieved_document_ids"])
        writer.writeheader()
        writer.writerow({"claim_id": 1, "retrieved_document_ids": json.dumps([20, 10])})
    assert read_rankings(p) == {1: [20, 10]}


def test_no_gold_data_is_error():
    with pytest.raises(ValueError, match="No annotated"):
        gold_cases(CORPUS, [CLAIMS[-1]])


def test_retrieval_run_requires_matching_dataset_hashes(tmp_path):
    details = tmp_path / "details.csv"
    details.write_text("claim_id,retrieved_document_ids\n", encoding="utf8")
    summary = {"split": "train", "sha256": {"corpus": "abc", "claims": "xyz"},
               "method": "dense", "git_commit": "123"}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf8")
    assert validate_retrieval_report(details, "abc", "xyz", "train")["method"] == "dense"
    with pytest.raises(ValueError, match="do not match"):
        validate_retrieval_report(details, "abc", "xyz", "dev")


def test_cli_saves_oracle_and_selected_reports(tmp_path, monkeypatch):
    from scripts import verification as script

    data = tmp_path / "data"
    data.mkdir()
    for filename, records in (("corpus.jsonl", CORPUS), ("claims_train.jsonl", CLAIMS)):
        (data / filename).write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf8")

    class MockConfig:
        _commit_hash = "mock-revision"

    class MockModel:
        config = MockConfig()

    class MockTorch:
        __version__ = "mock"

    class MockVerifier:
        model = MockModel()
        torch = MockTorch()
        device = "cpu"

        def __init__(self, model_name):
            pass

        def predict(self, pairs, batch_size):
            return [{"entailment": .7, "neutral": .1, "contradiction": .2}
                    for _ in pairs]

    monkeypatch.setattr(script, "NliVerifier", MockVerifier)
    output = tmp_path / "results"
    assert script.main(["--data", str(data), "--output", str(output)]) == 0
    report = json.loads((output / "summary.json").read_text(encoding="utf8"))
    assert report["evaluated_claim_document_pairs"] == 2
    assert report["model_revision"] == "mock-revision"
    assert report["results"]["oracle"]["count"] == 2
    assert (output / "oracle.csv").is_file()
    assert (output / "selected.csv").is_file()
