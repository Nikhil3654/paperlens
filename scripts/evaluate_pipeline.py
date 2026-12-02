"""Validate and officially score a complete SciFact *training* run.

No model loading or new inference. We invoke AI2's unmodified official evaluator
from an external clone, and preserve its output and the exact source hashes.
The dev/test splits are deliberately disabled here until configuration freeze.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from src.scifact import file_hash, read_jsonl

ALLOWED_LABELS = {"SUPPORT", "CONTRADICT"}
EXPECTED_METRICS = (
    "abstract_label_only", "abstract_rationalized", "sentence_selection", "sentence_label"
)


def validate_predictions(claims: list[dict], corpus: list[dict], predictions: list[dict]) -> dict:
    """Fail closed on partial, misordered or out-of-range SciFact predictions."""
    gold_ids = [c["id"] for c in claims]
    pred_ids = [p.get("id") for p in predictions]
    if len(gold_ids) != len(set(gold_ids)) or any(type(i) is not int for i in gold_ids):
        raise ValueError("Gold claim IDs are not unique integers")
    if pred_ids != gold_ids:
        raise ValueError("Predictions must contain every claim exactly once, in original order")

    documents = {str(d["doc_id"]): d["abstract"] for d in corpus}
    if len(documents) != len(corpus):
        raise ValueError("Duplicate corpus document IDs")
    predicted_pairs = 0
    claims_with_predictions = 0
    for record in predictions:
        evidence = record.get("evidence")
        if not isinstance(evidence, dict):
            raise ValueError(f"Claim {record['id']}: evidence must be an object")
        claims_with_predictions += bool(evidence)
        for doc_id, item in evidence.items():
            if not isinstance(doc_id, str) or doc_id not in documents:
                raise ValueError(f"Claim {record['id']}: invalid document ID {doc_id}")
            if not isinstance(item, dict) or item.get("label") not in ALLOWED_LABELS:
                raise ValueError(f"Claim {record['id']}, document {doc_id}: unsupported verdict")
            sentences = item.get("sentences")
            if (not isinstance(sentences, list) or not sentences
                    or any(type(i) is not int or i < 0 or i >= len(documents[doc_id])
                           for i in sentences) or len(set(sentences)) != len(sentences)):
                raise ValueError(f"Claim {record['id']}, document {doc_id}: invalid sentence IDs")
            predicted_pairs += 1
    return {
        "claims": len(claims),
        "claims_with_predicted_evidence": claims_with_predictions,
        "claims_without_predicted_evidence": len(claims) - claims_with_predictions,
        "predicted_document_pairs": predicted_pairs,
    }


def validate_run_summary(summary: dict, claims: list[dict], corpus_path: Path,
                         claims_path: Path) -> None:
    """Catch stale, partial, wrong-split results before running official scoring."""
    if summary.get("split") != "train" or summary.get("partial_run") is not False:
        raise ValueError("Only complete SciFact train predictions are allowed in this milestone")
    if summary.get("claims") != len(claims):
        raise ValueError("Run summary count does not match gold claim count")
    expected_hashes = {"corpus": file_hash(corpus_path), "claims": file_hash(claims_path)}
    if summary.get("sha256") != expected_hashes:
        raise ValueError("Dataset hashes disagree with the pipeline run summary")
    if not summary.get("git_commit"):
        raise ValueError("Pipeline run summary lacks a Git commit")


def top1_predictions(results: list[dict], originals: list[dict]) -> list[dict]:
    """Keep only positive evidence originating from retrieval rank 1.

    This is a *post-hoc restriction* of the original model predictions, not a
    separately timed top-1 model run and not a gold-informed selection.
    """
    if [r.get("claim_id") for r in results] != [p["id"] for p in originals]:
        raise ValueError("Detailed results do not match ordered prediction IDs")
    top1 = []
    for result, original in zip(results, originals):
        remaining = {}
        for source in result.get("sources", []):
            if source.get("retrieval_rank") != 1:
                continue
            doc = str(source["doc_id"])
            if doc not in original["evidence"]:
                raise ValueError(f"Top-1 source {doc} missing from exported prediction")
            if doc in remaining:
                raise ValueError("Duplicate top-1 source")
            remaining[doc] = original["evidence"][doc]
        top1.append({"id": original["id"], "evidence": remaining})
    return top1


def annotation_audit(claims: list[dict], predictions: list[dict]) -> tuple[dict, list[dict]]:
    """Diagnostics only; gold annotation absence is NOT a negative truth label."""
    rows = []
    for claim, pred in zip(claims, predictions):
        annotated = claim.get("evidence") or {}
        predicted = pred["evidence"]
        gold_docs = set(annotated)
        predicted_docs = set(predicted)
        matches = gold_docs & predicted_docs
        matching_labels = 0
        matching_rationales = 0
        for doc in matches:
            labels = {rat["label"] for rat in annotated[doc]}
            if predicted[doc]["label"] in labels:
                matching_labels += 1
                rat_sets = [set(r["sentences"]) for r in annotated[doc]]
                if any(rs.issubset(set(predicted[doc]["sentences"][:max(3, len(rs))]))
                       for rs in rat_sets):
                    matching_rationales += 1
        rows.append({
            "claim_id": claim["id"],
            "has_gold_annotation": bool(annotated),
            "gold_document_count": len(gold_docs),
            "predicted_document_count": len(predicted_docs),
            "correct_document_and_label_count": matching_labels,
            "correct_document_label_rationale_count": matching_rationales,
            "gold_documents_not_predicted": len(gold_docs - predicted_docs),
            "predicted_docs_without_gold_annotation": len(predicted_docs - gold_docs),
        })
    return {
        "claims_with_gold_annotations": sum(r["has_gold_annotation"] for r in rows),
        "claims_without_gold_annotations": sum(not r["has_gold_annotation"] for r in rows),
        "annotated_claims_with_no_predicted_evidence": sum(
            r["has_gold_annotation"] and r["predicted_document_count"] == 0 for r in rows),
        "unannotated_claims_with_predicted_evidence": sum(
            not r["has_gold_annotation"] and r["predicted_document_count"] > 0 for r in rows),
        "matching_gold_document_and_label_pairs": sum(
            r["correct_document_and_label_count"] for r in rows),
        "matching_gold_document_label_and_rationale_pairs": sum(
            r["correct_document_label_rationale_count"] for r in rows),
        "warning": "No annotation does not prove a false scientific prediction; official scores only measure dataset annotations.",
    }, rows


def run_official(evaluator: Path, labels: Path, predictions: Path, metrics: Path) -> dict:
    if not evaluator.is_file():
        raise FileNotFoundError(
            f"Official evaluator not found: {evaluator}. Clone https://github.com/allenai/scifact-evaluator")
    command = [sys.executable, str(evaluator), "--labels_file", str(labels),
               "--preds_file", str(predictions), "--metrics_output_file", str(metrics),
               "--verbose"]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError("Official SciFact evaluation failed:\n" + result.stderr + result.stdout)
    data = json.loads(metrics.read_text(encoding="utf-8"))
    for key in EXPECTED_METRICS:
        for stat in ("precision", "recall", "f1"):
            name = f"{key}_{stat}"
            val = data.get(name)
            if not isinstance(val, (float, int)) or not math.isfinite(val) or not 0 <= val <= 1:
                raise ValueError(f"Evaluator returned invalid metric: {name}")
    return data


def get_git_commit(evaluator: Path) -> str | None:
    result = subprocess.run(["git", "-C", str(evaluator.parent.parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a complete SciFact train run using AI2's official evaluator")
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True,
                        help="Path to external scifact-evaluator/evaluator/eval.py")
    parser.add_argument("--output", type=Path, default=Path("reports/official_evaluation"))
    parser.add_argument("--compare-top1", action="store_true",
                        help="Score a post-hoc top-1 subset using the same results.jsonl")
    args = parser.parse_args(argv)

    corpus_path = (args.data / "corpus.jsonl").resolve()
    labels_path = (args.data / "claims_train.jsonl").resolve()
    predictions_path = args.predictions.resolve()
    evaluator_path = args.evaluator.resolve()
    output = args.output.resolve()
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
    corpus = list(read_jsonl(corpus_path))
    claims = list(read_jsonl(labels_path))
    predictions = list(read_jsonl(predictions_path))
    summary_path = predictions_path.parent / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Pipeline run summary missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validate_run_summary(summary, claims, corpus_path, labels_path)
    counts = validate_predictions(claims, corpus, predictions)
    audit, audit_rows = annotation_audit(claims, predictions)

    output.mkdir(parents=True, exist_ok=True)
    official_metrics = run_official(evaluator_path, labels_path, predictions_path,
                                    output / "official_full.json")
    ablation = None
    if args.compare_top1:
        detailed_path = predictions_path.parent / "results.jsonl"
        detailed = list(read_jsonl(detailed_path))
        top1 = top1_predictions(detailed, predictions)
        validate_predictions(claims, corpus, top1)
        top1_file = output / "top1_predictions.jsonl"
        write_jsonl(top1_file, top1)
        ablation = run_official(evaluator_path, labels_path, top1_file,
                               output / "official_top1.json")

    with (output / "per_claim_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)

    report = {
        "dataset": "SciFact official train split",
        "evaluation": "AI2 unmodified scifact-evaluator/evaluator/eval.py --verbose",
        "pipeline_git_commit": summary["git_commit"],
        "evaluator_git_commit": get_git_commit(evaluator_path),
        "evaluator_sha256": file_hash(evaluator_path),
        "dataset_sha256": {"corpus": file_hash(corpus_path), "claims": file_hash(labels_path)},
        "predictions_sha256": file_hash(predictions_path),
        "pipeline_settings": {
            key: summary.get(key) for key in (
                "retrieval_model", "verifier_model", "verifier_model_revision",
                "sentence_ranker", "sentence_model", "top_documents", "citation_sentences")
        },
        "validation": counts,
        "annotation_audit": audit,
        "official_full": official_metrics,
        "official_top1": ablation,
        "notes": [
            "Scores are on the training split; these are not held-out generalization results.",
            "Top1 is a post-hoc filter of the SAME inference run, not a separately timed experiment.",
            "An unannotated source is not automatically scientifically false or neutral.",
            "Official abstract rationalized F1 and sentence label F1 are primary evidence-grounded metrics.",
            "Freeze model selection and thresholds before evaluating the dev split.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Official SciFact training evaluation saved to:", output)
    for name, scores in (("Full top-3", official_metrics), ("Top-1 post-hoc", ablation)):
        if scores:
            print(f"{name}: abstract label F1={scores['abstract_label_only_f1']:.4f}; "
                  f"rationalized F1={scores['abstract_rationalized_f1']:.4f}; "
                  f"sentence label F1={scores['sentence_label_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
