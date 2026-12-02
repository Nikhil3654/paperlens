"""One controlled citation-NLI consistency experiment on existing SciFact TRAIN outputs.

Compares unchanged rank-one predictions with a fixed agreement-only abstention
rule, using the *same official evaluator*. Runs one NLI inference pass on saved
citation text; no embedding, retrieval or cross-encoder inference is repeated.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from scripts.evaluate_pipeline import (
    get_git_commit, run_official, validate_predictions, validate_run_summary, write_jsonl,
)
from src.citation_consistency import check_citations, diagnostic_counts, make_predictions
from src.evidence_acceptance import validate_sources
from src.scifact import file_hash, read_jsonl
from src.verification import MODEL_NAME, NliVerifier

PRIMARY = "abstract_rationalized_f1"
SECONDARY = "sentence_label_f1"
RECALL = "abstract_rationalized_recall"


def git_sha() -> str | None:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--run", type=Path, required=True, help="Original pipeline_train directory")
    parser.add_argument("--evaluator", type=Path, required=True, help="Official evaluator/eval.py")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    data, run, output, evaluator = (
        path.resolve() for path in (args.data, args.run, args.output, args.evaluator)
    )
    if output == run or output in run.parents or run in output.parents:
        raise ValueError("Output directory must not overwrite or nest within the saved run")

    corpus_path = data / "corpus.jsonl"
    labels_path = data / "claims_train.jsonl"
    corpus, claims = list(read_jsonl(corpus_path)), list(read_jsonl(labels_path))
    results = list(read_jsonl(run / "results.jsonl"))
    original = list(read_jsonl(run / "predictions.jsonl"))
    saved_summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    validate_run_summary(saved_summary, claims, corpus_path, labels_path)
    if saved_summary.get("top_documents") != 3 or saved_summary.get("citation_sentences") != 3:
        raise ValueError("Expected the previously evaluated top-3, three-citation run")
    validate_predictions(claims, corpus, original)
    validate_sources(results, original)
    if len(results) != len(claims):
        raise ValueError("Detailed results must contain every claim")

    started = time.perf_counter()
    # Gold labels are not passed to either the model or the acceptance rule.
    model = NliVerifier(MODEL_NAME, device=args.device)
    reviews = check_citations(results, corpus, model, batch_size=args.batch_size)
    baseline, agreement = make_predictions(results, reviews)
    validate_predictions(claims, corpus, baseline)
    validate_predictions(claims, corpus, agreement)

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "top1_predictions.jsonl", baseline)
    write_jsonl(output / "agreement_predictions.jsonl", agreement)
    top1_metrics = run_official(
        evaluator, labels_path, output / "top1_predictions.jsonl", output / "top1_metrics.json"
    )
    agreement_metrics = run_official(
        evaluator, labels_path, output / "agreement_predictions.jsonl", output / "agreement_metrics.json"
    )
    annotated = {c["id"]: (c.get("evidence") or {}) for c in claims}
    with (output / "citation_reviews.csv").open("w", newline="", encoding="utf-8") as out:
        columns = [
            "claim_id", "doc_id", "document_verdict", "citation_verdict", "status",
            "sentence_ids", "citation_nli_score_uncalibrated", "gold_document_annotated",
            "gold_document_label", "citation_text",
        ]
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for review in reviews:
            rationale = annotated[review["claim_id"]].get(str(review["doc_id"])) or []
            writer.writerow({
                **{field: review[field] for field in (
                    "claim_id", "doc_id", "document_verdict", "citation_verdict", "status",
                    "citation_nli_score_uncalibrated", "citation_text",
                )},
                "sentence_ids": json.dumps(review["sentence_ids"]),
                "gold_document_annotated": bool(rationale),
                "gold_document_label": "/".join(sorted({r["label"] for r in rationale})),
            })
    checks = diagnostic_counts(reviews, claims)
    # One predeclared rule. If it does not improve primary F1 while retaining
    # sentence F1 and >=90% of baseline rationale recall, retain top1.
    acceptable = (
        agreement_metrics[PRIMARY] > top1_metrics[PRIMARY]
        and agreement_metrics[SECONDARY] >= top1_metrics[SECONDARY]
        and agreement_metrics[RECALL] >= 0.90 * top1_metrics[RECALL]
    )
    report = {
        "experiment": "Citation-only NLI agreement vs unchanged top-one baseline",
        "split": "train", "claims": len(claims), "model": MODEL_NAME,
        "model_revision": getattr(model.model.config, "_commit_hash", None),
        "device": model.device, "git_commit": git_sha(),
        "pipeline_commit": saved_summary["git_commit"],
        "dataset_sha256": saved_summary["sha256"],
        "source_results_sha256": file_hash(run / "results.jsonl"),
        "source_predictions_sha256": file_hash(run / "predictions.jsonl"),
        "evaluator_sha256": file_hash(evaluator),
        "evaluator_commit": get_git_commit(evaluator),
        "inference_seconds": round(time.perf_counter() - started, 3),
        "counts": checks, "official_top1": top1_metrics,
        "official_agreement": agreement_metrics,
        "agreement_meets_predeclared_gate": acceptable,
        "provisional_choice": "agreement" if acceptable else "top1",
        "decision_rule": {
            "primary": "abstract_rationalized_f1 must increase",
            "secondary": "sentence_label_f1 must not decrease",
            "recall_floor": "abstract_rationalized_recall >= 90% of top1 baseline",
        },
        "notes": [
            "Claim annotations are used only for official scoring and post-inference diagnostics.",
            "No new documents or citations are added; the rule can only abstain.",
            "Full-abstract and citation NLI are the same model, so agreement is not independent validation.",
            "NLI scores are uncalibrated and agreement does not prove a citation is scientifically valid.",
            "TRAIN results have been explored; the dev split remains reserved for a final frozen run.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Citation review:", checks)
    print(f"Top-1 rationale F1={top1_metrics[PRIMARY]:.4f}; "
          f"agreement F1={agreement_metrics[PRIMARY]:.4f}")
    print("Provisional policy:", report["provisional_choice"])
    print("Saved:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
