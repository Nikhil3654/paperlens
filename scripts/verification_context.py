"""Compare evidence context for the same annotated SciFact claim-document pairs.

This is a diagnostic experiment on gold *documents*, not end-to-end
scientific claim verification. Oracle and oracle_window consult gold rationales;
full_abstract includes all text but does not localise supporting evidence.
All modes use the same verifier, corpus, claim split, and evaluation code.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from scripts.verification import git_sha, save_rows
from src.scifact import file_hash, read_jsonl
from src.verification import (
    MODEL_NAME, NliVerifier, evidence_text, gold_cases, has_complete_rationale,
    make_inputs, make_rows, score_rows, select_sentence_ids,
)

MODES = (
    "oracle",
    "oracle_window",
    "full_abstract",
    "selected_1",
    "selected_2",
    "selected_3",
)


def build_context_tasks(cases: list[dict], mode: str) -> list[dict]:
    """Build paired inputs, using gold sentence IDs only for oracle diagnostics."""
    if mode not in MODES:
        raise ValueError(f"Unknown evidence context: {mode}")
    if mode == "oracle":
        return make_inputs(cases, "oracle")
    if mode.startswith("selected_"):
        top_n = int(mode.rsplit("_", 1)[1])
        return make_inputs(cases, "selected", top_n=top_n)

    tasks = []
    for case in cases:
        abstract = case["abstract"]
        if mode == "full_abstract":
            ids = tuple(range(len(abstract)))
        else:  # gold rationale plus one sentence on either side
            ids = tuple(sorted({neighbor
                                for gold_id in case["oracle_ids"]
                                for neighbor in (gold_id - 1, gold_id, gold_id + 1)
                                if 0 <= neighbor < len(abstract)}))
        tasks.append({
            "case": case,
            "sentence_ids": ids,
            "premise": evidence_text(abstract, ids),
            "has_gold_rationale": has_complete_rationale(ids, case["gold_sets"]),
        })
    return tasks


def evaluate_context(tasks: list[dict], verifier, mode: str, batch_size: int) -> tuple[dict, list[dict]]:
    start = time.perf_counter()
    scores = verifier.predict([(t["premise"], t["case"]["claim"]) for t in tasks],
                              batch_size=batch_size)
    rows = make_rows(tasks, scores, mode)
    report = score_rows(rows, mode)
    report["inference_seconds"] = round(time.perf_counter() - start, 3)
    return report, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate scientific evidence context ablations")
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--output", type=Path, default=Path("reports/verification_context"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="First N claims for debugging; 0 = all")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.limit < 0:
        parser.error("--batch-size must be positive and --limit nonnegative")

    corpus_path = args.data / "corpus.jsonl"
    claims_path = args.data / f"claims_{args.split}.jsonl"
    corpus = list(read_jsonl(corpus_path))
    claims = list(read_jsonl(claims_path))
    if args.limit:
        claims = claims[:args.limit]
    cases = gold_cases(corpus, claims)
    verifier = NliVerifier(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in args.modes:
        tasks = build_context_tasks(cases, mode)
        summary, rows = evaluate_context(tasks, verifier, mode, args.batch_size)
        save_rows(args.output / f"{mode}.csv", rows)
        results[mode] = summary
        print(f"{mode}: macro-F1={summary['macro_f1_known_gold']:.4f}, "
              f"accuracy={summary['conditional_accuracy']:.4f}, "
              f"joint={summary['correct_with_complete_rationale_rate']:.4f}")

    report = {
        "dataset": "SciFact official release",
        "experiment": "paired evidence context ablation on annotated gold document pairs",
        "split": args.split,
        "partial_run": bool(args.limit),
        "evaluated_claim_document_pairs": len(cases),
        "model": args.model,
        "device": verifier.device,
        "model_revision": getattr(verifier.model.config, "_commit_hash", None),
        "python_version": platform.python_version(),
        "torch_version": verifier.torch.__version__,
        "git_commit": git_sha(),
        "sha256": {"corpus": file_hash(corpus_path), "claims": file_hash(claims_path)},
        "modes": args.modes,
        "batch_size": args.batch_size,
        "results": results,
        "notes": [
            "All comparisons use identical annotated claim-document pairs.",
            "Oracle and oracle_window use gold evidence: diagnostic, not deployable.",
            "Full_abstract is a label-only context diagnostic, not an evidence citation method.",
            "Selected modes use lexical sentence selection without gold sentence IDs.",
            "Neutral predictions are abstentions on known positive evidence, not verified negatives.",
            "Scores are not official SciFact leaderboard metrics; probabilities are uncalibrated.",
            "Long abstracts may truncate to the NLI model's token limit.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved:", args.output / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
