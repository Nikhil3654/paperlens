"""Offline checks of benchmark validation and official evaluator invocation.

The stub evaluator only exercises the interface; it is NOT the official scorer.
"""
import json
from pathlib import Path

import pytest

from scripts.evaluate_pipeline import (
    annotation_audit, main, top1_predictions, validate_predictions, validate_run_summary,
)
from src.scifact import file_hash

CORPUS = [
    {"doc_id": 10, "abstract": ["first", "second", "third"], "title": "A"},
    {"doc_id": 11, "abstract": ["another", "later"], "title": "B"},
]
CLAIMS = [
    {"id": 1, "claim": "X", "evidence": {"10": [{"sentences": [1], "label": "SUPPORT"}]}},
    {"id": 2, "claim": "Y", "evidence": {}},
]
PREDS = [
    {"id": 1, "evidence": {"10": {"label": "SUPPORT", "sentences": [1, 0]},
                           "11": {"label": "CONTRADICT", "sentences": [0]}}},
    {"id": 2, "evidence": {}},
]
RESULTS = [
    {"claim_id": 1, "sources": [
        {"doc_id": 10, "retrieval_rank": 1}, {"doc_id": 11, "retrieval_rank": 2}
    ]},
    {"claim_id": 2, "sources": []},
]


def write_jsonl(path: Path, records):
    path.write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")


def test_valid_predictions_and_counts():
    assert validate_predictions(CLAIMS, CORPUS, PREDS) == {
        "claims": 2, "claims_with_predicted_evidence": 1,
        "claims_without_predicted_evidence": 1, "predicted_document_pairs": 2
    }


@pytest.mark.parametrize("bad", [
    PREDS[:1],
    [PREDS[1], PREDS[0]],
    [PREDS[0], PREDS[0]],
])
def test_reject_missing_misordered_duplicate_claims(bad):
    with pytest.raises(ValueError, match="exactly once"):
        validate_predictions(CLAIMS, CORPUS, bad)


@pytest.mark.parametrize("bad_evidence", [
    {"999": {"label": "SUPPORT", "sentences": [0]}},
    {"10": {"label": "INSUFFICIENT", "sentences": [0]}},
    {"10": {"label": "SUPPORT", "sentences": [10]}},
    {"10": {"label": "SUPPORT", "sentences": [-1]}},
    {"10": {"label": "SUPPORT", "sentences": [True]}},
    {"10": {"label": "SUPPORT", "sentences": [0, 0]}},
    {"10": {"label": "SUPPORT", "sentences": []}},
])
def test_reject_bad_docs_labels_and_sentence_indices(bad_evidence):
    bad = [{"id": 1, "evidence": bad_evidence}, PREDS[1]]
    with pytest.raises(ValueError):
        validate_predictions(CLAIMS, CORPUS, bad)


def test_top1_is_true_subset_of_full_predictions():
    predicted = top1_predictions(RESULTS, PREDS)
    assert predicted == [
        {"id": 1, "evidence": {"10": {"label": "SUPPORT", "sentences": [1, 0]}}},
        {"id": 2, "evidence": {}},
    ]
    assert validate_predictions(CLAIMS, CORPUS, predicted)["predicted_document_pairs"] == 1


def test_top1_cannot_inject_a_new_source():
    broken = [{"claim_id": 1, "sources": [{"doc_id": 123, "retrieval_rank": 1}]}, RESULTS[1]]
    with pytest.raises(ValueError, match="missing"):
        top1_predictions(broken, PREDS)


def test_top1_rejects_unmatched_claims():
    with pytest.raises(ValueError, match="ordered"):
        top1_predictions(list(reversed(RESULTS)), PREDS)


def test_annotation_audit_does_not_call_unannotated_claims_negative():
    audit, rows = annotation_audit(CLAIMS, PREDS)
    assert audit["claims_with_gold_annotations"] == 1
    assert audit["claims_without_gold_annotations"] == 1
    assert audit["matching_gold_document_and_label_pairs"] == 1
    assert audit["matching_gold_document_label_and_rationale_pairs"] == 1
    assert rows[0]["predicted_docs_without_gold_annotation"] == 1
    assert "not prove" in audit["warning"]


def test_summary_rejects_partial_or_mismatched_hashes(tmp_path):
    corpus_path, claims_path = tmp_path / "corpus.jsonl", tmp_path / "claims_train.jsonl"
    write_jsonl(corpus_path, CORPUS)
    write_jsonl(claims_path, CLAIMS)
    summary = {"split": "train", "partial_run": False, "claims": len(CLAIMS),
               "git_commit": "sha", "sha256": {"corpus": file_hash(corpus_path),
                                                 "claims": file_hash(claims_path)}}
    validate_run_summary(summary, CLAIMS, corpus_path, claims_path)
    with pytest.raises(ValueError, match="complete"):
        validate_run_summary({**summary, "partial_run": True}, CLAIMS, corpus_path, claims_path)
    with pytest.raises(ValueError, match="hashes"):
        validate_run_summary({**summary, "sha256": {}}, CLAIMS, corpus_path, claims_path)
    with pytest.raises(ValueError, match="complete"):
        validate_run_summary({**summary, "split": "dev"}, CLAIMS, corpus_path, claims_path)


def test_cli_invokes_external_scorer_and_writes_audit(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    corpus_path, gold_path = data / "corpus.jsonl", data / "claims_train.jsonl"
    write_jsonl(corpus_path, CORPUS)
    write_jsonl(gold_path, CLAIMS)
    run = tmp_path / "pipeline_train"
    run.mkdir()
    write_jsonl(run / "predictions.jsonl", PREDS)
    write_jsonl(run / "results.jsonl", RESULTS)
    (run / "summary.json").write_text(json.dumps({
        "split": "train", "partial_run": False, "claims": len(CLAIMS),
        "git_commit": "fake-commit", "sha256": {"corpus": file_hash(corpus_path),
                                                  "claims": file_hash(gold_path)},
        "retrieval_model": "mock",
    }))
    path = tmp_path / "external" / "evaluator" / "eval.py"
    path.parent.mkdir(parents=True)
    path.write_text('''
import argparse, json
parser = argparse.ArgumentParser()
parser.add_argument('--labels_file')
parser.add_argument('--preds_file')
parser.add_argument('--metrics_output_file')
parser.add_argument('--verbose', action='store_true')
a = parser.parse_args()
assert a.verbose
assert len(open(a.labels_file).readlines()) == len(open(a.preds_file).readlines()) == 2
scores = {}
for key in ('abstract_label_only','abstract_rationalized','sentence_selection','sentence_label'):
    for stat in ('precision','recall','f1'):
        scores[f'{key}_{stat}'] = 0.5
open(a.metrics_output_file, 'w').write(json.dumps(scores))
''', encoding="utf-8")
    output = tmp_path / "reports"
    assert main(["--data", str(data), "--predictions", str(run / "predictions.jsonl"),
                 "--evaluator", str(path), "--output", str(output), "--compare-top1"]) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["evaluation"].startswith("AI2")
    assert report["pipeline_git_commit"] == "fake-commit"
    assert report["official_full"]["sentence_label_f1"] == 0.5
    assert report["official_top1"]["abstract_rationalized_f1"] == 0.5
    assert (output / "official_full.json").exists()
    assert (output / "official_top1.json").exists()
    assert (output / "per_claim_audit.csv").exists()
    assert validate_predictions(CLAIMS, CORPUS, list(
        json.loads(x) for x in (output / "top1_predictions.jsonl").read_text().splitlines()))


def test_cli_refuses_partial_run_before_launching_scorer(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_jsonl(data / "corpus.jsonl", CORPUS)
    write_jsonl(data / "claims_train.jsonl", CLAIMS)
    run = tmp_path / "run"
    run.mkdir()
    write_jsonl(run / "predictions.jsonl", PREDS)
    (run / "summary.json").write_text(json.dumps({"split": "train", "partial_run": True}))
    with pytest.raises(ValueError, match="complete"):
        main(["--data", str(data), "--predictions", str(run / "predictions.jsonl"),
              "--evaluator", str(tmp_path / "nonexistent.py")])
