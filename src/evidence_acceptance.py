"""Deterministic acceptance policies over already predicted evidence sources.

Scores are uncalibrated NLI probabilities, not probabilities of scientific truth.
No policy reads gold annotations or changes labels or citation sentence IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AcceptancePolicy:
    name: str
    max_rank: int
    first_threshold: float = 0.0
    later_threshold: float = 0.0


POLICIES = (
    AcceptancePolicy("top1", 1),
    AcceptancePolicy("top2", 2),
    AcceptancePolicy("top3", 3),
    AcceptancePolicy("top1_70", 1, .70),
    AcceptancePolicy("top1_85", 1, .85),
    AcceptancePolicy("rank_gate_70_85", 3, .70, .85),
    AcceptancePolicy("rank_gate_70_95", 3, .70, .95),
    AcceptancePolicy("rank_gate_85_95", 3, .85, .95),
    AcceptancePolicy("rank_gate_0_90", 3, 0, .90),
)


def validate_sources(results, predictions, max_rank=3):
    """Require a complete match between detailed sources and exported predictions."""
    if [r['claim_id'] for r in results] != [p['id'] for p in predictions]:
        raise ValueError('Detailed results and predictions must have identical ordered claim IDs')
    for result, prediction in zip(results, predictions):
        seen_docs, seen_ranks = set(), set()
        for source in result['sources']:
            doc = str(source['doc_id'])
            rank = source['retrieval_rank']
            score = source['nli_score_uncalibrated']
            if type(rank) is not int or not 1 <= rank <= max_rank or rank in seen_ranks:
                raise ValueError('Invalid or duplicate retrieval rank')
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Invalid uncalibrated NLI score')
            if doc in seen_docs or prediction['evidence'].get(doc) != {
                'label': source['verdict'], 'sentences': source['sentence_ids']
            }:
                raise ValueError('Detailed sources disagree with exported predictions')
            seen_docs.add(doc)
            seen_ranks.add(rank)
        if seen_docs != set(prediction['evidence']):
            raise ValueError('Missing detailed evidence sources')


def accepted_sources(sources, policy: AcceptancePolicy):
    """Use actual retrieval rank; never promote rank 2 to rank 1."""
    return [s for s in sources if s['retrieval_rank'] <= policy.max_rank
            and s['nli_score_uncalibrated'] >= (
                policy.first_threshold if s['retrieval_rank'] == 1 else policy.later_threshold)]


def filter_predictions(results, policy: AcceptancePolicy):
    return [{'id': r['claim_id'], 'evidence': {
        str(s['doc_id']): {'label': s['verdict'], 'sentences': s['sentence_ids']}
        for s in accepted_sources(r['sources'], policy)
    }} for r in results]
