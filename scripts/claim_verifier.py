"""Run PaperLens end-to-end verification on SciFact or on one supplied claim.

Use `--split train` for development. Do not tune parameters on dev.
The SciFact prediction export is scored in the *next* project milestone.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from scripts.verification import git_sha
from src.claim_verifier import scifact_predictions, verify_claims
from src.scifact import file_hash, read_jsonl
from src.verification import MODEL_NAME, NliVerifier

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def retrieve_dense(corpus: list[dict], claims: list[dict], cache: Path) -> dict[int, list[int]]:
    # Reuse the same validated embedding and ranking code as the prior benchmark.
    from scripts.retrieval import dense_rankings
    return dense_rankings(corpus, claims, cache_dir=cache, model_name=EMBEDDING_MODEL)


def write_jsonl(path: Path, entries: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for item in entries:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PaperLens evidence-grounded claim verification")
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="train")
    parser.add_argument("--claim", help="Verify a single entered claim instead of the dataset split")
    parser.add_argument("--output", type=Path, default=Path("reports/claim_verifier"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/retrieval"))
    parser.add_argument("--top-documents", type=int, default=3)
    parser.add_argument("--citation-sentences", type=int, default=3)
    parser.add_argument("--sentence-ranker", choices=("lexical", "cross_encoder"), default="cross_encoder")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="First N claims for a smoke run, 0=all")
    args = parser.parse_args(argv)
    if min(args.top_documents, args.citation_sentences, args.batch_size) < 1 or args.limit < 0:
        parser.error("top-documents, citation-sentences and batch-size must be positive; limit >= 0")
    if args.claim is not None and not args.claim.strip():
        parser.error("--claim must contain text")
    if args.claim is not None and args.limit:
        parser.error("--limit cannot be combined with --claim")

    corpus_path = args.data / "corpus.jsonl"
    corpus = list(read_jsonl(corpus_path))
    claims_path = args.data / f"claims_{args.split}.jsonl"
    if args.claim is not None:
        claims = [{"id": 0, "claim": args.claim}]
    else:
        claims = list(read_jsonl(claims_path))
        if args.limit:
            claims = claims[:args.limit]
    if not claims:
        parser.error("No claims selected")

    started = time.perf_counter()
    rankings = retrieve_dense(corpus, claims, args.cache)
    nli = NliVerifier(MODEL_NAME)
    ranker = None
    if args.sentence_ranker == "cross_encoder":
        from sentence_transformers import CrossEncoder
        ranker = CrossEncoder(RERANKER_MODEL, max_length=256)

    predictions = verify_claims(
        corpus, claims, rankings, nli, sentence_ranker=ranker,
        ranker_method=args.sentence_ranker, top_documents=args.top_documents,
        citation_sentences=args.citation_sentences, batch_size=args.batch_size,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "results.jsonl", predictions)
    write_jsonl(args.output / "predictions.jsonl", scifact_predictions(predictions))

    report = {
        "experiment": "End-to-end SciFact retrieval, NLI verification and sentence ranking",
        "split": "user_claim" if args.claim is not None else args.split,
        "partial_run": args.limit > 0 or args.claim is not None,
        "claims": len(claims),
        "documents_in_corpus": len(corpus),
        "retrieval_model": EMBEDDING_MODEL,
        "verifier_model": MODEL_NAME,
        "verifier_model_revision": getattr(nli.model.config, "_commit_hash", None),
        "sentence_ranker": args.sentence_ranker,
        "sentence_model": RERANKER_MODEL if ranker is not None else None,
        "top_documents": args.top_documents,
        "citation_sentences": args.citation_sentences,
        "device": nli.device,
        "git_commit": git_sha(),
        "python_version": platform.python_version(),
        "sha256": {"corpus": file_hash(corpus_path),
                   "claims": file_hash(claims_path) if args.claim is None else None},
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "predicted_verdict_counts": {
            label: sum(r["verdict"] == label for r in predictions)
            for label in ("SUPPORT", "CONTRADICT", "CONFLICTING", "INSUFFICIENT")
        },
        "notes": [
            "No gold annotations are used during inference.",
            "INSUFFICIENT means the model did not identify support or contradiction in the searched candidates.",
            "NLI scores are uncalibrated. Citation selection does not establish citation faithfulness.",
            "Full abstracts may be truncated by NLI model input limits.",
            "Predictions have not yet been scored with the official SciFact evaluator.",
            "Use the training split for changes; freeze settings before official dev evaluation.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(predictions)} claims; saved to {args.output}")
    print("Aggregate model verdicts:", report["predicted_verdict_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
