"""Fast, model-free tests for the scientific verification context experiment."""

import json

import pytest

from scripts import verification_context as context_script
from scripts.verification_context import build_context_tasks
from src.verification import gold_cases

CORPUS = [
    {"doc_id": 5, "title": "Example", "abstract": [
        "A background sentence.",
        "Treatment increased survival.",
        "The experiment measured survival rates.",
        "An unrelated final sentence.",
    ]},
]
CLAIMS = [
    {"id": 11, "claim": "Treatment increased survival.",
     "evidence": {"5": [{"label": "SUPPORT", "sentences": [1, 2]}]}},
    {"id": 12, "claim": "Treatment reduced survival.",
     "evidence": {"5": [{"label": "CONTRADICT", "sentences": [1]}]}},
    {"id": 13, "claim": "Unlabeled claim.", "evidence": {}},
]


def test_oracle_context_has_complete_rationale_and_includes_neighbors():
    cases = gold_cases(CORPUS, CLAIMS)
    oracle = build_context_tasks(cases, "oracle")
    window = build_context_tasks(cases, "oracle_window")
    assert oracle[0]["sentence_ids"] == (1, 2)
    assert window[0]["sentence_ids"] == (0, 1, 2, 3)
    assert all(row["has_gold_rationale"] for row in window)


def test_full_abstract_is_all_sentences_not_a_gold_selection():
    cases = gold_cases(CORPUS, CLAIMS)
    tasks = build_context_tasks(cases, "full_abstract")
    assert all(task["sentence_ids"] == (0, 1, 2, 3) for task in tasks)
    assert tasks[0]["premise"] == " ".join(CORPUS[0]["abstract"])


def test_selected_mode_ignores_gold_rationale_positions():
    cases = gold_cases(CORPUS, CLAIMS)
    before = build_context_tasks(cases, "selected_2")[0]["sentence_ids"]
    cases[0]["oracle_ids"] = (0,)
    cases[0]["gold_sets"] = [(0,)]
    after = build_context_tasks(cases, "selected_2")[0]["sentence_ids"]
    assert before == after


def test_mode_selection_and_bounds():
    cases = gold_cases(CORPUS, CLAIMS)
    assert len(build_context_tasks(cases, "selected_1")[0]["sentence_ids"]) == 1
    assert len(build_context_tasks(cases, "selected_3")[0]["sentence_ids"]) == 3
    with pytest.raises(ValueError, match="Unknown evidence context"):
        build_context_tasks(cases, "not_a_mode")
    # At the start of an abstract, no negative sentence IDs are allowed.
    cases[0]["oracle_ids"] = (0,)
    assert build_context_tasks(cases, "oracle_window")[0]["sentence_ids"] == (0, 1)


def test_cli_generates_paired_reports_without_downloading_model(tmp_path, monkeypatch):
    data = tmp_path / "scifact"
    data.mkdir()
    for filename, rows in (("corpus.jsonl", CORPUS), ("claims_train.jsonl", CLAIMS)):
        (data / filename).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    class MockVerifier:
        device = "cpu"
        torch = type("MockTorch", (), {"__version__": "mock"})()
        model = type("MockModel", (), {"config": type("Config", (), {"_commit_hash": "modelsha"})()})()

        def __init__(self, _model):
            pass

        def predict(self, pairs, batch_size=8):
            return [{"entailment": 0.75, "neutral": 0.05, "contradiction": 0.20}
                    for _ in pairs]

    monkeypatch.setattr(context_script, "NliVerifier", MockVerifier)
    output = tmp_path / "outputs"
    assert context_script.main(["--data", str(data), "--output", str(output),
                                "--modes", "oracle", "selected_2"]) == 0
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert report["evaluated_claim_document_pairs"] == 2
    assert report["modes"] == ["oracle", "selected_2"]
    assert report["results"]["oracle"]["count"] == 2
    assert (output / "oracle.csv").is_file()
    assert (output / "selected_2.csv").is_file()
    assert not (output / "full_abstract.csv").exists()
