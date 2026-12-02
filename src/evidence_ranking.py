"""Label-free sentence ranking and gold-reference evaluation for SciFact.

Gold sentence IDs are used ONLY by ``evaluate_selection``. Never pass them
into a ranker or a pretrained model at inference time.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence


def lexical_ranking(claim: str, abstract: Sequence[str]) -> list[int]:
    """Rank sentences exactly as the existing lexical top-k verifier does."""
    terms = set(re.findall(r"[a-z0-9]+", claim.lower()))
    scores = [len(terms & set(re.findall(r"[a-z0-9]+", s.lower()))) for s in abstract]
    return sorted(range(len(abstract)), key=lambda i: (-scores[i], i))


def score_ranking(scores: Iterable[float], sentence_count: int) -> list[int]:
    """Return sentence indices sorted by cross-encoder score, breaking ties by index."""
    values = [float(v) for v in scores]
    if len(values) != sentence_count or any(not math.isfinite(v) for v in values):
        raise ValueError("Sentence scores must be finite and match the abstract length")
    return sorted(range(sentence_count), key=lambda i: (-values[i], i))


def evaluate_selection(selected: Iterable[int], gold_sets: Iterable[Iterable[int]]) -> dict:
    """Compare selected sentences with alternative gold rationale sets.

    Complete coverage requires *all* sentences from at least one annotated
    rationale. Token-level entailment/citation faithfulness is not measured.
    For precision/recall/F1 choose the reference rationale with highest F1;
    these auxiliary statistics are distinct from official SciFact scores.
    """
    chosen = set(selected)
    rationales = [set(g) for g in gold_sets]
    if not rationales or any(not r for r in rationales):
        raise ValueError("At least one nonempty gold rationale is required")
    complete = any(r.issubset(chosen) for r in rationales)
    outcomes = []
    for gold in rationales:
        overlap = len(chosen & gold)
        precision = overlap / len(chosen) if chosen else 0.0
        recall = overlap / len(gold)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        outcomes.append((f1, recall, precision))
    f1, recall, precision = max(outcomes)
    return {
        "complete_rationale": complete,
        "sentence_precision": precision,
        "sentence_recall": recall,
        "sentence_f1": f1,
    }


def rank_cases(cases: list[dict], method: str, k: int = 3, scorer=None, batch_size: int = 16) -> list[dict]:
    """Rank and assess sentences in annotated gold documents.

    ``scorer.predict`` accepts (claim, sentence) pairs and returns numeric
    relevance scores. All selection occurs before gold IDs are inspected.
    """
    if method not in {"lexical", "cross_encoder"}:
        raise ValueError(f"Unknown sentence ranker: {method}")
    if k < 1 or batch_size < 1:
        raise ValueError("k and batch_size must be positive")
    if not cases:
        raise ValueError("No annotated cases")
    score_lists = None
    if method == "cross_encoder":
        if scorer is None:
            raise ValueError("cross_encoder requires a scorer")
        pairs = [(case["claim"], sentence) for case in cases for sentence in case["abstract"]]
        raw = scorer.predict(pairs, batch_size=batch_size)
        scores = [float(v) for v in raw]
        if len(scores) != len(pairs):
            raise ValueError("Cross-encoder returned an incorrect number of scores")
        score_lists = []
        offset = 0
        for case in cases:
            n = len(case["abstract"])
            score_lists.append(scores[offset:offset + n])
            offset += n
    rows = []
    for i, case in enumerate(cases):
        abstract = case["abstract"]
        ranking = (lexical_ranking(case["claim"], abstract) if method == "lexical"
                   else score_ranking(score_lists[i], len(abstract)))
        selected = tuple(sorted(ranking[:k]))
        metric = evaluate_selection(selected, case["gold_sets"])
        rows.append({
            "method": method,
            "claim_id": case["claim_id"],
            "doc_id": case["doc_id"],
            "claim": case["claim"],
            "gold_label": case["gold_label"],
            "ranked_sentence_ids": ranking[:k],
            "selected_sentence_ids": selected,
            "gold_sentence_sets": case["gold_sets"],
            **metric,
        })
    return rows


def summarize(rows: list[dict], method: str, k: int) -> dict:
    if not rows:
        raise ValueError("No selection results")
    return {
        "method": method,
        "k": k,
        "claim_document_pairs": len(rows),
        "unique_claims": len({r["claim_id"] for r in rows}),
        "complete_rationale_count": sum(r["complete_rationale"] for r in rows),
        "complete_rationale_rate": sum(r["complete_rationale"] for r in rows) / len(rows),
        "sentence_precision": sum(r["sentence_precision"] for r in rows) / len(rows),
        "sentence_recall": sum(r["sentence_recall"] for r in rows) / len(rows),
        "sentence_f1": sum(r["sentence_f1"] for r in rows) / len(rows),
    }
