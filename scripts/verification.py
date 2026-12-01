"""Run a reproducible SciFact NLI baseline on Kaggle or locally.

The supervised oracle/selected evaluation is limited to annotated claim-document
pairs. Optional retrieved-top1 analysis does not label unannotated retrieved
papers as neutral and is NOT the official end-to-end SciFact F1 score.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path

from src.scifact import file_hash, read_jsonl
from src.verification import (
    MODEL_NAME, NliVerifier, gold_cases, make_inputs, make_retrieved_inputs,
    make_rows, score_rows,
)


def read_rankings(path: Path) -> dict[int, list[int]]:
    rankings = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            claim_id = int(row["claim_id"])
            if claim_id in rankings:
                raise ValueError(f"Duplicate retrieval result for claim {claim_id}")
            ids = json.loads(row["retrieved_document_ids"])
            if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
                raise ValueError(f"Invalid retrieval ranking for claim {claim_id}")
            rankings[claim_id] = ids
    return rankings



def validate_retrieval_report(details_path: Path, corpus_hash: str, claims_hash: str, split: str) -> dict:
    """Refuse a retrieved-evidence comparison using a mismatched dataset run."""
    path = details_path.with_name("summary.json")
    if not path.is_file():
        raise FileNotFoundError(f"Expected retrieval run metadata: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    hashes = report.get("sha256") or {}
    if (report.get("split") != split or hashes.get("corpus") != corpus_hash
            or hashes.get("claims") != claims_hash):
        raise ValueError("Retrieval results do not match this SciFact split/dataset")
    return {"method": report.get("method"), "git_commit": report.get("git_commit"),
            "sha256": hashes}

def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def save_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot save an empty prediction file")
    with path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, list) else value
                          for key, value in row.items()} for row in rows)


def evaluate_model(tasks: list[dict], verifier, mode: str, batch_size: int) -> tuple[dict, list[dict]]:
    start = time.perf_counter()
    pairs = [(task["premise"], task["case"]["claim"]) for task in tasks]
    scores = verifier.predict(pairs, batch_size=batch_size)
    rows = make_rows(tasks, scores, mode)
    summary = score_rows(rows, mode)
    summary["inference_seconds"] = round(time.perf_counter() - start, 3)
    return summary, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate pretrained NLI on SciFact evidence")
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--output", type=Path, default=Path("reports/verification"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--selected-sentences", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Debug sample; 0 = full split")
    parser.add_argument("--retrieval-details", type=Path,
                        help="Optional details.csv from BM25, dense or hybrid retrieval")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.selected_sentences < 1 or args.limit < 0:
        parser.error("Batch size and selected sentences must be positive; limit must be nonnegative")
    corpus_path = args.data / "corpus.jsonl"
    claim_path = args.data / f"claims_{args.split}.jsonl"
    corpus = list(read_jsonl(corpus_path))
    claims = list(read_jsonl(claim_path))
    if args.limit:
        claims = claims[:args.limit]
    cases = gold_cases(corpus, claims)
    verifier = NliVerifier(args.model)
    outputs = {}
    retrieval_source = None
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in ("oracle", "selected"):
        tasks = make_inputs(cases, mode, top_n=args.selected_sentences)
        summary, rows = evaluate_model(tasks, verifier, mode, args.batch_size)
        save_rows(args.output / f"{mode}.csv", rows)
        outputs[mode] = summary
        print(f"{mode}: {summary['count']} cases, macro-F1={summary['macro_f1_known_gold']:.4f}")
    if args.retrieval_details:
        retrieval_source = validate_retrieval_report(
            args.retrieval_details, file_hash(corpus_path), file_hash(claim_path), args.split)
        rankings = read_rankings(args.retrieval_details)
        tasks = make_retrieved_inputs(corpus, claims, rankings, top_n=args.selected_sentences)
        summary, rows = evaluate_model(tasks, verifier, "retrieved_top1", args.batch_size)
        save_rows(args.output / "retrieved_top1.csv", rows)
        outputs["retrieved_top1"] = summary
        print(f"retrieved_top1: known annotated doc {summary['known_gold_document_count']}/{summary['count']}")

    report = {
        "dataset": "SciFact official release",
        "split": args.split,
        "partial_run": bool(args.limit),
        "evaluated_claim_document_pairs": len(cases),
        "model": args.model,
        "device": verifier.device,
        "python_version": platform.python_version(),
        "model_revision": getattr(verifier.model.config, "_commit_hash", None),
        "retrieval_source": retrieval_source,
        "torch_version": verifier.torch.__version__,
        "batch_size": args.batch_size,
        "selected_sentences": args.selected_sentences,
        "git_commit": git_sha(),
        "sha256": {"corpus": file_hash(corpus_path), "claims": file_hash(claim_path)},
        "experiment": "oracle vs lexical sentence selection on gold docs; optional retrieved top1 diagnostic",
        "results": outputs,
        "notes": [
            "Gold labels are SUPPORT/CONTRADICT only. Neutral predictions are abstentions, not confirmed negatives.",
            "Model probabilities are uncalibrated; do not interpret them as verified confidence.",
            "Oracle uses a complete gold rationale. Selected uses lexical overlap within a gold document.",
            "Retrieved top1 predictions are scored conditionally when the selected document is annotated; other documents are UNLABELED, not negative.",
            "These are evidence-pair metrics, not official SciFact abstract/sentence F1.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved:", args.output / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
