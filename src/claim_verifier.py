"""End-to-end scientific claim verification on a fixed abstract corpus.

Inference never reads SciFact gold evidence, cited_doc_ids or rationale offsets.
The output is a *model assessment of the searched corpus*, not a factual guarantee.
NLI probabilities are uncalibrated. Citation ranking does not prove entailment.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from src.evidence_ranking import lexical_ranking, score_ranking
from src.verification import NLI_LABELS, VERDICT_MAP


def _documents(corpus: Sequence[dict]) -> dict[int, dict]:
    documents = {}
    for document in corpus:
        doc_id = document["doc_id"]
        if type(doc_id) is not int or doc_id < 0 or doc_id in documents:
            raise ValueError("Document IDs must be unique non-negative integers")
        abstract = document["abstract"]
        if not isinstance(abstract, list) or any(not isinstance(s, str) for s in abstract):
            raise ValueError(f"Invalid abstract for document {doc_id}")
        documents[doc_id] = document
    if not documents:
        raise ValueError("Corpus must contain at least one document")
    return documents


def _nli_decision(probabilities: Mapping[str, float]) -> tuple[str, float]:
    if set(probabilities) != set(NLI_LABELS):
        raise ValueError(f"NLI scores must contain exactly {NLI_LABELS}")
    if any(not math.isfinite(float(x)) or float(x) < 0 or float(x) > 1
           for x in probabilities.values()):
        raise ValueError("NLI scores must be finite probabilities in [0, 1]")
    label = max(NLI_LABELS, key=lambda name: float(probabilities[name]))
    return VERDICT_MAP[label], float(probabilities[label])


def aggregate_verdict(document_verdicts: Sequence[str]) -> str:
    """Summarize predictions without treating missing annotations as negatives."""
    labels = set(document_verdicts)
    if labels - {"SUPPORT", "CONTRADICT", "INSUFFICIENT"}:
        raise ValueError("Unknown document verdict")
    if {"SUPPORT", "CONTRADICT"}.issubset(labels):
        return "CONFLICTING"
    if "SUPPORT" in labels:
        return "SUPPORT"
    if "CONTRADICT" in labels:
        return "CONTRADICT"
    return "INSUFFICIENT"


def verify_claims(
    corpus: Sequence[dict],
    claims: Sequence[dict],
    rankings: Mapping[int, Sequence[int]],
    verifier,
    sentence_ranker=None,
    *,
    ranker_method: str = "cross_encoder",
    top_documents: int = 3,
    citation_sentences: int = 3,
    batch_size: int = 8,
    ranking_batch_size: int = 16,
    ranking_chunk_size: int = 1024,
    evidence_policy: str = "top1",
) -> list[dict]:
    """Verify claims using precomputed *model* retrieval rankings.

    `verifier.predict([(abstract, claim)], batch_size=...)` returns NLI scores.
    `sentence_ranker.predict([(claim, sentence)], batch_size=...)` returns scores.
    No gold labels or rationale IDs are passed to either model.
    """
    if not claims:
        raise ValueError("At least one claim is required")
    if evidence_policy not in {"top1", "all"}:
        raise ValueError("evidence_policy must be top1 or all")
    if ranker_method not in {"lexical", "cross_encoder"}:
        raise ValueError("ranker_method must be lexical or cross_encoder")
    if ranker_method == "cross_encoder" and sentence_ranker is None:
        raise ValueError("Cross-encoder sentence ranking requires a loaded ranker")
    if min(top_documents, citation_sentences, batch_size, ranking_batch_size,
           ranking_chunk_size) < 1:
        raise ValueError("All document, sentence, and batch limits must be positive")

    documents = _documents(corpus)
    tasks = []
    seen_claims = set()
    for claim in claims:
        claim_id, text = claim["id"], claim["claim"]
        if type(claim_id) is not int or claim_id in seen_claims:
            raise ValueError("Claim IDs must be unique integers")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Claim {claim_id} has no text")
        seen_claims.add(claim_id)
        ranking = rankings.get(claim_id)
        if ranking is None or not ranking:
            raise ValueError(f"Missing retrieved documents for claim {claim_id}")
        selected = []
        seen_documents = set()
        for doc_id in ranking:
            if type(doc_id) is not int or doc_id not in documents:
                raise ValueError(f"Claim {claim_id} has invalid retrieved document {doc_id}")
            if doc_id in seen_documents:
                raise ValueError(f"Duplicate retrieved document {doc_id} for claim {claim_id}")
            seen_documents.add(doc_id)
            if len(selected) < top_documents and documents[doc_id]["abstract"]:
                selected.append(doc_id)
        if not selected:
            raise ValueError(f"No nonempty retrieved abstracts for claim {claim_id}")
        for position, doc_id in enumerate(selected, 1):
            tasks.append({"claim_id": claim_id, "claim": text, "document": documents[doc_id],
                          "retrieval_rank": position})

    pairs = [(" ".join(task["document"]["abstract"]), task["claim"]) for task in tasks]
    probabilities = verifier.predict(pairs, batch_size=batch_size)
    if len(probabilities) != len(tasks):
        raise ValueError("Verifier returned the wrong number of NLI predictions")

    candidates = []
    for task, scores in zip(tasks, probabilities):
        label, score = _nli_decision(scores)
        candidates.append({**task, "verdict": label, "nli_score": score,
                           "nli_probabilities": {key: float(scores[key]) for key in NLI_LABELS}})

    # Rank evidence only for documents assigned a positive verdict. Neutral
    # candidate documents are inspected but do not become unsupported citations.
    # Match the OFFICIAL top-1 post-processing ablation exactly: a positive
    # rank-two/three document must NEVER be promoted when rank one is neutral.
    # All candidates can still be NLI-scored for comparison/diagnostics.
    positive = [item for item in candidates
                if item["verdict"] != "INSUFFICIENT"
                and (evidence_policy == "all" or item["retrieval_rank"] == 1)]
    if ranker_method == "cross_encoder":
        offsets = []
        sentence_pairs = []
        for item in positive:
            sentences = item["document"]["abstract"]
            offsets.append((len(sentence_pairs), len(sentences)))
            sentence_pairs.extend((item["claim"], sentence) for sentence in sentences)
        all_scores = []
        for start in range(0, len(sentence_pairs), ranking_chunk_size):
            chunk = sentence_pairs[start:start + ranking_chunk_size]
            scores = sentence_ranker.predict(chunk, batch_size=ranking_batch_size)
            values = [float(x) for x in scores]
            if len(values) != len(chunk):
                raise ValueError("Sentence ranker returned the wrong number of scores")
            all_scores.extend(values)
        for item, (start, count) in zip(positive, offsets):
            item["ranked_ids"] = score_ranking(all_scores[start:start + count], count)
    else:
        for item in positive:
            item["ranked_ids"] = lexical_ranking(item["claim"], item["document"]["abstract"])

    grouped = {claim["id"]: [] for claim in claims}
    for item in positive:
        doc = item["document"]
        chosen = sorted(item["ranked_ids"][:citation_sentences])
        if not chosen:
            continue
        grouped[item["claim_id"]].append({
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "retrieval_rank": item["retrieval_rank"],
            "verdict": item["verdict"],
            "nli_score_uncalibrated": item["nli_score"],
            "nli_probabilities": item["nli_probabilities"],
            "sentence_ids": chosen,
            "evidence": [{"sentence_id": i, "text": doc["abstract"][i]} for i in chosen],
        })

    output = []
    for claim in claims:
        sources = grouped[claim["id"]]
        output.append({
            "claim_id": claim["id"],
            "claim": claim["claim"],
            "verdict": aggregate_verdict([item["verdict"] for item in sources]),
            "documents_checked": sum(t["claim_id"] == claim["id"] for t in tasks),
            "sources": sources,
            "interpretation": "Model predictions for the searched corpus; not established scientific truth.",
        })
    return output


def scifact_predictions(results: Sequence[dict]) -> list[dict]:
    """Export official SciFact prediction records; never output neutral labels."""
    predictions = []
    for result in results:
        evidence = {}
        for source in result["sources"]:
            if source["verdict"] not in {"SUPPORT", "CONTRADICT"}:
                continue
            evidence[str(source["doc_id"])] = {
                "label": source["verdict"],
                "sentences": source["sentence_ids"],
            }
        predictions.append({"id": result["claim_id"], "evidence": evidence})
    return predictions
