"""SciFact sentence evidence ranking: lexical versus pretrained cross-encoder.

This is a supervised *evaluation on gold documents*, not end-to-end
retrieval/verification. Ranking does not read gold sentence IDs; annotations
are used only for scoring. No NLI model or verdict is trained here.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from scripts.verification import git_sha
from src.evidence_ranking import rank_cases, summarize
from src.scifact import file_hash, read_jsonl
from src.verification import gold_cases

METHODS = ("lexical", "cross_encoder")
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def save_details(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, tuple)) else value
                             for key, value in row.items()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare evidence sentence rankers on SciFact")
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--output", type=Path, default=Path("reports/evidence_ranking"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--model", default=DEFAULT_RERANKER)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="First N claims for smoke tests; 0 = full split")
    args = parser.parse_args(argv)
    if args.k < 1 or args.batch_size < 1 or args.limit < 0:
        parser.error("k and batch-size must be positive; limit must be nonnegative")
    corpus_path = args.data / "corpus.jsonl"
    claim_path = args.data / f"claims_{args.split}.jsonl"
    corpus = list(read_jsonl(corpus_path))
    claims = list(read_jsonl(claim_path))
    if args.limit:
        claims = claims[:args.limit]
    cases = gold_cases(corpus, claims)
    args.output.mkdir(parents=True, exist_ok=True)

    results = {}
    for method in dict.fromkeys(args.methods):
        scorer = None
        model_name = None
        if method == "cross_encoder":
            # Imports and downloads occur only if cross-encoder evaluation is requested.
            from sentence_transformers import CrossEncoder
            scorer = CrossEncoder(args.model, max_length=256)
            model_name = args.model
        start = time.perf_counter()
        rows = rank_cases(cases, method=method, k=args.k, scorer=scorer,
                          batch_size=args.batch_size)
        summary = summarize(rows, method, args.k)
        summary["ranking_seconds"] = round(time.perf_counter() - start, 3)
        summary["model"] = model_name
        save_details(args.output / f"{method}.csv", rows)
        results[method] = summary
        print(f"{method}: rationale coverage@{args.k}="
              f"{summary['complete_rationale_rate']:.4f} "
              f"({summary['complete_rationale_count']}/{len(cases)})")
    report = {
        "dataset": "SciFact official release",
        "experiment": "Sentence evidence ranker comparison on annotated gold documents",
        "split": args.split,
        "partial_run": bool(args.limit),
        "gold_document_pairs": len(cases),
        "k": args.k,
        "git_commit": git_sha(),
        "sha256": {"corpus": file_hash(corpus_path), "claims": file_hash(claim_path)},
        "results": results,
        "notes": [
            "Ranking uses claims and abstract sentences only; labels are scoring references.",
            "Gold documents are provided; results are not end-to-end claim verification.",
            "Complete rationale requires all annotated sentences from at least one gold rationale.",
            "Sentence precision/recall/F1 use the best-matching alternative gold rationale and are not official SciFact scores.",
            "Keep dev labels untouched until selecting all hyperparameters using train.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved:", args.output / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
