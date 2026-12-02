"""Check whether cited abstract sentences agree with a document-level NLI verdict.

Only existing rank-one *positive* sources are checked. This module does not use
SciFact annotations during inference and never creates new evidence predictions.
The second NLI pass tests model self-consistency; agreement is not proof that a
citation logically entails a claim or that the underlying research is true.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.claim_verifier import _nli_decision
from src.evidence_acceptance import POLICIES, filter_predictions


def citation_tasks(results: Sequence[dict], corpus: Sequence[dict]) -> list[dict]:
    """Validate and construct citation-only NLI inputs for existing rank-one sources."""
    documents = {str(d["doc_id"]): d for d in corpus}
    if len(documents) != len(corpus):
        raise ValueError("Duplicate corpus document IDs")
    tasks = []
    seen_claims = set()
    for result in results:
        claim_id = result["claim_id"]
        if type(claim_id) is not int or claim_id in seen_claims:
            raise ValueError("Claim IDs must be unique integers")
        seen_claims.add(claim_id)
        claim = result.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(f"Missing claim text for claim {claim_id}")
        rank_one = [s for s in result.get("sources", []) if s.get("retrieval_rank") == 1]
        if len(rank_one) > 1:
            raise ValueError(f"More than one rank-one source for claim {claim_id}")
        if not rank_one:
            continue
        source = rank_one[0]
        doc_id = str(source["doc_id"])
        if doc_id not in documents:
            raise ValueError(f"Unknown document ID {doc_id}")
        abstract = documents[doc_id]["abstract"]
        ids = source.get("sentence_ids")
        if (not isinstance(ids, list) or not ids
                or any(type(i) is not int or i < 0 or i >= len(abstract) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"Invalid cited sentence IDs for claim {claim_id}")
        if source.get("verdict") not in {"SUPPORT", "CONTRADICT"}:
            raise ValueError("Only positive verdicts may have cited sentences")
        expected_evidence = [{"sentence_id": i, "text": abstract[i]} for i in ids]
        if source.get("evidence") != expected_evidence:
            raise ValueError(f"Citation text does not match corpus for claim {claim_id}")
        tasks.append({
            "claim_id": claim_id, "doc_id": int(doc_id), "claim": claim,
            "document_verdict": source["verdict"], "sentence_ids": ids[:],
            "citation_text": " ".join(abstract[i] for i in ids),
        })
    return tasks


def check_citations(
    results: Sequence[dict], corpus: Sequence[dict], verifier, *, batch_size: int = 8
) -> list[dict]:
    """Run one NLI check on the *actual cited sentences* for each rank-one source."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    tasks = citation_tasks(results, corpus)
    if not tasks:
        return []
    scores = verifier.predict(
        [(task["citation_text"], task["claim"]) for task in tasks],
        batch_size=batch_size,
    )
    if len(scores) != len(tasks):
        raise ValueError("Verifier returned an unexpected number of citation predictions")
    reviews = []
    for task, probability in zip(tasks, scores):
        verdict, score = _nli_decision(probability)
        status = ("agree" if verdict == task["document_verdict"] else
                  "neutral" if verdict == "INSUFFICIENT" else "opposite")
        reviews.append({
            **task,
            "citation_verdict": verdict,
            "citation_nli_score_uncalibrated": score,
            "citation_nli_probabilities": dict(probability),
            "status": status,
        })
    return reviews


def make_predictions(results: Sequence[dict], reviews: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """Return fixed top-one baseline and strict-agreement ablation predictions.

    The review may *remove* a rank-one prediction, but cannot invent labels,
    documents or sentence IDs. Every claim remains in the original order.
    """
    baseline = filter_predictions(results, POLICIES[0])
    expected = {(r["claim_id"], str(s["doc_id"]))
                for r in results for s in r["sources"] if s["retrieval_rank"] == 1}
    mapped = {}
    for review in reviews:
        key = (review["claim_id"], str(review["doc_id"]))
        if key in mapped:
            raise ValueError("Duplicate citation review")
        mapped[key] = review
    if set(mapped) != expected:
        raise ValueError("Citation reviews do not match rank-one prediction sources")
    strict = []
    for result, original in zip(results, baseline):
        filtered = {}
        for doc_id, evidence in original["evidence"].items():
            review = mapped[(result["claim_id"], doc_id)]
            if review["document_verdict"] != evidence["label"]:
                raise ValueError("Citation review original verdict disagrees with predictions")
            if review["status"] == "agree" and review["citation_verdict"] == evidence["label"]:
                filtered[doc_id] = evidence
        strict.append({"id": result["claim_id"], "evidence": filtered})
    return baseline, strict


def diagnostic_counts(reviews: Sequence[dict], gold_claims: Sequence[dict]) -> dict:
    """Inspect annotated evidence *after* inference; unannotated != false."""
    claims = {c["id"]: c for c in gold_claims}
    counts = {
        "rank_one_positive_sources_reviewed": len(reviews),
        "agreed": 0, "citation_neutral": 0, "citation_opposite": 0,
        "annotated_documents_reviewed": 0,
        "gold_matching_document_verdicts_rejected": 0,
        "gold_mismatching_document_verdicts_rejected": 0,
        "unannotated_documents_rejected": 0,
    }
    for review in reviews:
        counts[{"agree": "agreed", "neutral": "citation_neutral", "opposite": "citation_opposite"}[review["status"]]] += 1
        claim = claims[review["claim_id"]]
        annotations = (claim.get("evidence") or {}).get(str(review["doc_id"]))
        if annotations:
            counts["annotated_documents_reviewed"] += 1
        if review["status"] == "agree":
            continue
        if not annotations:
            counts["unannotated_documents_rejected"] += 1
        elif any(item["label"] == review["document_verdict"] for item in annotations):
            counts["gold_matching_document_verdicts_rejected"] += 1
        else:
            counts["gold_mismatching_document_verdicts_rejected"] += 1
    return counts
