"""Benchmark QASPER pilot paragraph retrieval (train diagnostics, NOT held-out QA)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from math import ceil
from time import perf_counter

from src.qasper_evaluation import (
    extract_questions, gold_coverage, predictions_for_results,
    score_evidence, summarize, validate_source,
)
from src.qasper_pilot import DEFAULT_ROOT, load_corpus, load_hf_rows, read_local_rows


def select_balanced_questions(questions, limit: int):
    """Deterministic round-robin sampling across paper IDs, not paper-prefix only."""
    if limit == 0 or limit >= len(questions):
        return questions
    groups = {}
    for q in questions:
        groups.setdefault(q.paper_id, []).append(q)
    sampled = []
    while len(sampled) < limit:
        progress = False
        for paper_id in sorted(groups):
            if groups[paper_id] and len(sampled) < limit:
                sampled.append(groups[paper_id].pop(0))
                progress = True
        if not progress:
            break
    return sampled


def evaluate(root: Path, source_rows: list[dict], *, modes: list[str],
             ks: list[int], max_questions: int = 30,
             rerank: bool = False, retrieve=None, loaded_bundle=None) -> tuple[dict, list[dict]]:
    """Run paper-scoped retrieval once per question/mode, then score each k."""
    from src.qasper_search import load_or_build_index, query_pilot

    if not ks or any(k < 1 or k > 20 for k in ks):
        raise ValueError("All k values must be between 1 and 20")
    if not modes or any(mode not in ("semantic", "hybrid") for mode in modes):
        raise ValueError("Choose semantic and/or hybrid")
    if max_questions < 0:
        raise ValueError("--max-questions must be nonnegative")
    corpus, manifest = load_corpus(root)
    raw, by_chunk = validate_source(corpus, source_rows)
    all_questions = extract_questions(source_rows, {p["paper_id"] for p in corpus["papers"]})
    questions = select_balanced_questions(all_questions, max_questions)
    if not questions:
        raise ValueError("No questions to evaluate")
    bundle = loaded_bundle if loaded_bundle is not None else load_or_build_index(root)
    if bundle[0]["revision"] != corpus["revision"] or len(bundle[0]["chunks"]) != len(corpus["chunks"]):
        raise ValueError("Loaded index does not match the benchmark corpus")
    retrieval = retrieve or query_pilot
    run_rows = []
    report = {
        "dataset": "allenai/qasper", "split": "train", "revision": manifest["revision"],
        "corpus_sha256": manifest["corpus_sha256"], "pilot_papers": len(corpus["papers"]),
        "pilot_questions_total": len(all_questions), "evaluated_questions_per_mode": len(questions),
        "sampling": "deterministic round-robin across paper IDs, sorted by question ID within paper",
        "rerank": rerank, "k_values": sorted(set(ks)),
        "metric_note": "TRAIN-PILOT text-only paragraph Evidence F1; no Answer F1 or held-out score",
        "gold_coverage": gold_coverage(questions, raw),
        "modes": {},
    }
    for mode in modes:
        per_mode = []
        for q in questions:
            start = perf_counter()
            result = retrieval(q.question, root=root, mode=mode,
                               paper_id=q.paper_id, top_k=max(ks),
                               rerank=rerank, loaded_bundle=bundle)
            elapsed = perf_counter() - start
            retrieved = result["results"]
            if len(retrieved) > max(ks):
                raise ValueError("Retriever returned more than top_k results")
            item = {"mode": mode, "paper_id": q.paper_id, "question_id": q.question_id,
                    "question": q.question, "latency_s": round(elapsed, 4), "scores": {},
                    "predictions": {}}
            for k in sorted(set(ks)):
                evidence, paragraph_ids = predictions_for_results(
                    retrieved, q.paper_id, by_chunk, raw, k)
                item["scores"][str(k)] = score_evidence(evidence, q.evidence)
                # Save only identifiers, not reproduced source passages or gold answers.
                item["predictions"][str(k)] = paragraph_ids
            per_mode.append(item)
            run_rows.append(item)
        timings = sorted(item["latency_s"] for item in per_mode)
        p95_index = max(0, ceil(len(timings) * 0.95) - 1)
        report["modes"][mode] = {
            "scores": summarize(per_mode, sorted(set(ks))),
            "latency_s": {
                "mean": round(mean(timings), 4),
                "median": round(median(timings), 4),
                "p95": round(timings[p95_index], 4),
            },
        }
    return report, run_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path, help="Original QASPER rows (.json/.jsonl) matching indexed corpus")
    parser.add_argument("--mode", choices=["semantic", "hybrid", "both"], default="both")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--max-questions", type=int, default=30,
                        help="Number of deterministic pilot questions; 0 evaluates all")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--output", type=Path, help="Default: ROOT/evaluation/metrics.json")
    args = parser.parse_args(argv)
    _corpus, manifest = load_corpus(args.root)
    if args.source:
        rows = read_local_rows(args.source)
    else:
        if str(manifest["revision"]).startswith("local:"):
            parser.error("Local corpus requires --source with the original annotated rows")
        rows = load_hf_rows(manifest["revision"])
    modes = ["semantic", "hybrid"] if args.mode == "both" else [args.mode]
    report, per_question = evaluate(args.root, rows, modes=modes, ks=args.k,
                                    max_questions=args.max_questions, rerank=args.rerank)
    output = args.output or args.root / "evaluation" / "metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    audit = output.with_name("per_question.jsonl")
    with audit.open("w", encoding="utf-8") as handle:
        for record in per_question:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved metrics: {output}\nSaved question-level audit: {audit}")


if __name__ == "__main__":
    main()
