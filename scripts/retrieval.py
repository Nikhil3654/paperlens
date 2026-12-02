"""Reproducible SciFact document retrieval baseline using BM25.

Only evaluate claims with annotated evidence document IDs. Missing annotations
are not negative relevance labels. Scores are not directly BEIR leaderboard scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess

import numpy as np
from pathlib import Path


from src.scifact import file_hash, read_jsonl


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_corpus(records: list[dict]) -> tuple[list[int], list[list[str]]]:
    documents = sorted(records, key=lambda record: record["doc_id"])
    ids = [record["doc_id"] for record in documents]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate corpus document IDs")
    tokens = [tokenize(record["title"] + " " + " ".join(record["abstract"])) for record in documents]
    if not tokens or any(not terms for terms in tokens):
        raise ValueError("SciFact corpus contains empty documents")
    return ids, tokens


def evidence_ids(claim: dict) -> set[int]:
    """Return only document IDs with annotated supporting/refuting rationales."""
    evidence = claim.get("evidence") or {}
    return {int(doc_id) for doc_id, rationales in evidence.items() if rationales}


def score_ranking(ranked_ids: list[int], gold_ids: set[int], k: int = 10) -> dict:
    if not gold_ids:
        raise ValueError("Cannot score a claim without gold evidence documents")
    if k < 1:
        raise ValueError("k must be positive")
    top = ranked_ids[:k]
    hits = [1 if doc_id in gold_ids else 0 for doc_id in top]
    recall = sum(hits) / len(gold_ids)
    first = next((index for index, hit in enumerate(hits, 1) if hit), None)
    dcg = sum(hit / math.log2(index + 2) for index, hit in enumerate(hits))
    ideal = sum(1 / math.log2(index + 2) for index in range(min(len(gold_ids), k)))
    return {
        "recall_at_10": recall,
        "mrr_at_10": 1 / first if first else 0.0,
        "ndcg_at_10": dcg / ideal if ideal else 0.0,
        "hit_at_10": bool(first),
    }


def dense_rankings(
    corpus: list[dict],
    claims: list[dict],
    cache_dir: Path,
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 32,
    revision: str | None = None,
) -> dict[int, list[int]]:
    """Embed abstracts once and rank documents by normalized cosine similarity.

    The cache is keyed by a digest of model name and all corpus content; it
    cannot silently reuse embeddings from another corpus or model.
    """
    import hashlib
    from sentence_transformers import SentenceTransformer

    documents = sorted(corpus, key=lambda item: item["doc_id"])
    texts = [item["title"] + " " + " ".join(item["abstract"]) for item in documents]
    ids = [item["doc_id"] for item in documents]
    fingerprint = hashlib.sha256(json.dumps(
        {"model": model_name, **({"revision": revision} if revision else {}), "ids": ids, "texts": texts},
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()[:20]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"embeddings_{fingerprint}.npy"
    model = SentenceTransformer(model_name, **({"revision": revision} if revision else {}))
    if cache_file.exists():
        vectors = np.load(cache_file, allow_pickle=False)
        if vectors.shape[0] != len(documents):
            raise ValueError("Embedding cache and corpus have different lengths")
    else:
        vectors = model.encode(texts, batch_size=batch_size,
                               convert_to_numpy=True, normalize_embeddings=True,
                               show_progress_bar=True).astype("float32")
        np.save(cache_file, vectors)
    questions = [item["claim"] for item in claims]
    queries = model.encode(questions, batch_size=batch_size,
                           convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=True).astype("float32")
    similarities = queries @ vectors.T
    results = {}
    for claim, scores in zip(claims, similarities):
        # Deterministic tie break by doc ID; sort only top 100 for hybrid fusion.
        order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))[:100]
        results[claim["id"]] = [ids[i] for i in order]
    return results


def reciprocal_rank_fusion(first: list[int], second: list[int], k: int = 60) -> list[int]:
    """Fuse two rankings; ties resolve by document ID."""
    scores = {}
    for ranking in (first, second):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def evaluate(corpus: list[dict], claims: list[dict], k: int = 10,
             method: str = "bm25", cache_dir: Path | None = None) -> dict:
    if k != 10:
        raise ValueError("This benchmark uses k=10 for consistent output keys")
    if method not in {"bm25", "dense", "hybrid"}:
        raise ValueError(f"Unsupported retrieval method: {method}")
    ids, tokens = build_corpus(corpus)
    if method in {"bm25", "hybrid"}:
        from rank_bm25 import BM25Okapi
        bm25 = BM25Okapi(tokens)
    else:
        bm25 = None
    annotated = [claim for claim in claims if evidence_ids(claim)]
    if not annotated:
        raise ValueError("No annotated claims to evaluate")
    dense = (dense_rankings(corpus, annotated, cache_dir or Path("artifacts/retrieval"))
             if method in {"dense", "hybrid"} else {})
    rows = []
    for claim in annotated:
        gold = evidence_ids(claim)
        if bm25 is not None:
            scores = bm25.get_scores(tokenize(claim["claim"]))
            order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))[:100]
            lexical_ids = [ids[i] for i in order]
        if method == "bm25":
            ranked = lexical_ids[:k]
        elif method == "dense":
            ranked = dense[claim["id"]][:k]
        else:
            ranked = reciprocal_rank_fusion(lexical_ids, dense[claim["id"]])[:k]
        metrics = score_ranking(ranked, gold, k)
        rows.append({
            "claim_id": claim["id"], "claim": claim["claim"],
            "gold_document_ids": sorted(gold), "retrieved_document_ids": ranked,
            **metrics,
        })
    metric_names = ("recall_at_10", "mrr_at_10", "ndcg_at_10", "hit_at_10")
    summary = {name: sum(float(row[name]) for row in rows) / len(rows) for name in metric_names}
    return {"summary": {"evaluated_claims": len(rows),
                        "unannotated_claims_skipped": len(claims) - len(rows),
                        **summary}, "details": rows}


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate BM25 retrieval on SciFact annotated claims")
    parser.add_argument("--data", type=Path, default=Path("data/scifact"))
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--output", type=Path, default=Path("reports/scifact_retrieval"))
    parser.add_argument("--method", choices=("bm25", "dense", "hybrid"), default="bm25")
    parser.add_argument("--cache", type=Path, default=Path("artifacts/retrieval"))
    args = parser.parse_args(argv)
    corpus_path = args.data / "corpus.jsonl"
    claims_path = args.data / f"claims_{args.split}.jsonl"
    corpus = list(read_jsonl(corpus_path))
    claims = list(read_jsonl(claims_path))
    result = evaluate(corpus, claims, method=args.method, cache_dir=args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"dataset": "SciFact official release", "split": args.split, "method": args.method, "k": 10,
              "git_commit": git_sha(), "sha256": {"corpus": file_hash(corpus_path), "claims": file_hash(claims_path)},
              **result["summary"]}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "details.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result["details"][0].keys())
        writer.writeheader()
        for row in result["details"]:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
