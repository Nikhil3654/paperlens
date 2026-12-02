"""Offline tests. No downloaded models, dataset, or GPU required."""

import csv
import json

import pytest

from src.evidence_ranking import (
    evaluate_selection, lexical_ranking, rank_cases, score_ranking, summarize,
)
from src.verification import gold_cases, select_sentence_ids
from scripts import evidence_ranking as cli

CORPUS = [
    {"doc_id": 5, "title": "Study", "abstract": [
        "Exposure was measured.",
        "Therapy improved survival.",
        "The survival rate increased after treatment.",
        "These findings were replicated.",
    ]}
]
CLAIMS = [
    {"id": 10, "claim": "Therapy improved survival.",
     "evidence": {"5": [{"label": "SUPPORT", "sentences": [1, 2]}]}},
    {"id": 11, "claim": "Therapy worsened survival.",
     "evidence": {"5": [{"label": "CONTRADICT", "sentences": [1]}]}},
    {"id": 12, "claim": "Unannotated claim", "evidence": {}},
]


def test_lexical_ranking_matches_existing_selector():
    claim = "therapy survival"
    ranking = lexical_ranking(claim, CORPUS[0]["abstract"])
    assert tuple(sorted(ranking[:2])) == select_sentence_ids(claim, CORPUS[0]["abstract"], 2)


def test_cross_encoder_ties_are_deterministic():
    assert score_ranking([0.4, 0.9, 0.9, -1.0], 4) == [1, 2, 0, 3]


@pytest.mark.parametrize("bad", [[1, 2], [float("nan"), 1, 2, 3], [float("inf"), 1, 2, 3]])
def test_invalid_model_scores_are_rejected(bad):
    with pytest.raises(ValueError):
        score_ranking(bad, 4)


def test_complete_multi_sentence_rationale():
    assert not evaluate_selection([1], [[1, 2]])["complete_rationale"]
    assert evaluate_selection([1, 2], [[1, 2]])["complete_rationale"]
    assert evaluate_selection([3], [[0, 2], [3]])["complete_rationale"]


def test_auxiliary_sentence_metrics_use_best_matching_rationale():
    x = evaluate_selection([1, 3], [[1], [0, 2]])
    assert x["sentence_precision"] == 0.5
    assert x["sentence_recall"] == 1.0
    assert x["complete_rationale"]


def test_empty_gold_reference_not_scored_as_negative():
    with pytest.raises(ValueError):
        evaluate_selection([1, 2], [])


class FakeScorer:
    def predict(self, pairs, batch_size):
        assert batch_size == 2
        return [5.0 if "survival" in sentence else 0.0 for _, sentence in pairs]


def test_rank_cases_uses_no_gold_offsets_to_select():
    cases = gold_cases(CORPUS, CLAIMS)
    rows = rank_cases(cases, "cross_encoder", 2, FakeScorer(), batch_size=2)
    assert len(rows) == 2  # The unannotated claim is excluded, not negative.
    assert rows[0]["selected_sentence_ids"] == (1, 2)
    assert rows[0]["complete_rationale"]
    assert summarize(rows, "cross_encoder", 2)["claim_document_pairs"] == 2
    # Changing gold annotations must not change the rank order.
    original = rows[0]["ranked_sentence_ids"]
    cases[0]["gold_sets"] = [(0,)]
    rerun = rank_cases(cases, "cross_encoder", 2, FakeScorer(), batch_size=2)
    assert rerun[0]["ranked_sentence_ids"] == original


def test_lexical_no_model_import_needed():
    cases = gold_cases(CORPUS, CLAIMS)
    rows = rank_cases(cases, "lexical", 3)
    assert all(r["complete_rationale"] for r in rows)


def test_cli_smoke_uses_temp_scifact_files(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in CORPUS))
    (data / "claims_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in CLAIMS))
    monkeypatch.setattr(cli, "git_sha", lambda: "fakesha")
    output = tmp_path / "results"
    assert cli.main(["--data", str(data), "--methods", "lexical", "--output", str(output)]) == 0
    result = json.loads((output / "summary.json").read_text())
    assert result["gold_document_pairs"] == 2
    assert result["results"]["lexical"]["complete_rationale_rate"] == 1.0
    with (output / "lexical.csv").open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 2
