"""Paper-scoped evidence selection; no gold annotations are used at inference."""
from dataclasses import dataclass, asdict
import math
import random
from statistics import mean
from src.qasper_evaluation import score_evidence


@dataclass(frozen=True)
class Policy:
    kind: str
    cap: int = 3
    threshold: float = 0.0
    gap: float = 0.0


def rank_candidates(question, candidates, predict):
    scores = list(predict([(question, c['text']) for c in candidates]))
    if len(scores) != len(candidates) or not all(math.isfinite(float(s)) for s in scores):
        raise ValueError('Invalid relevance scores')
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return [{**candidates[i], 'logit': float(scores[i]), 'retrieval_rank': i+1} for i in order]


def unique_paragraphs(ranked):
    seen = set()
    result = []
    for c in ranked:
        if c['paragraph_id'] not in seen:
            result.append(c)
            seen.add(c['paragraph_id'])
    return result


def select(ranked20, ranked40, policy):
    """Return selected paragraph records and requested candidate depth.

    Fixed policy reproduces historical chunk-top-k then paragraph deduplication.
    Other policies deduplicate first, then apply a paragraph budget.
    Raw logits are ranking signals, not probabilities.
    """
    if policy.kind == 'fixed':
        return unique_paragraphs(ranked20[:policy.cap]), 20
    if policy.kind == 'unique':
        return unique_paragraphs(ranked20)[:policy.cap], 20
    if policy.kind not in ('threshold', 'gap', 'expand'):
        raise ValueError('Unknown policy')

    def choose(ranked):
        if not ranked:
            return []
        floor = policy.threshold
        if policy.kind in ('gap', 'expand'):
            floor = max(floor, ranked[0]['logit'] - policy.gap)
        return [c for c in unique_paragraphs(ranked) if c['logit'] >= floor][:policy.cap]

    chosen = choose(ranked20)
    if policy.kind == 'expand' and len(chosen) < 2 and len(ranked40) > len(ranked20):
        return choose(ranked40), 40
    return chosen, 20


def policies():
    result = [Policy('fixed', 3), Policy('fixed', 1), Policy('fixed', 5),
              Policy('unique', 3), Policy('unique', 5)]
    for cap in (3, 5):
        for threshold in (-6, -4, -2, 0, 2, 4, 6):
            result.append(Policy('threshold', cap, threshold))
            for gap in (1, 2, 4):
                result.extend([Policy('gap', cap, threshold, gap),
                               Policy('expand', cap, threshold, gap)])
    return result


def evaluate(rows, policy):
    output = []
    for row in rows:
        chosen, depth = select(row['ranked20'], row['ranked40'], policy)
        output.append(dict(question_id=row['question_id'], paper_id=row['paper_id'],
                           paragraph_ids=[c['paragraph_id'] for c in chosen], depth=depth,
                           count=len(chosen), **score_evidence([c['original_paragraph'] for c in chosen], row['evidence'])))
    return output


def aggregate(rows):
    if not rows:
        raise ValueError('Empty evaluation')
    text = [r for r in rows if r['has_text_gold']]
    accepted = [r for r in text if r['count']]
    return dict(questions=len(rows), text_gold_questions=len(text),
                evidence_f1=mean(r['f1'] for r in rows),
                text_gold_f1=mean(r['f1'] for r in text) if text else None,
                text_evidence_recall=mean(r['recall'] for r in text) if text else None,
                text_evidence_hit_rate=mean(r['hit'] for r in text) if text else None,
                returned_text_gold_hit_rate=mean(r['hit'] for r in accepted) if accepted else None,
                empty_rate=mean(r['count']==0 for r in rows),
                text_gold_empty_rate=mean(r['count']==0 for r in text) if text else None,
                mean_passages=mean(r['count'] for r in rows),
                expansion_rate=mean(r['depth']==40 for r in rows))


def paper_folds(rows, n=5, seed=42):
    ids = sorted({r['paper_id'] for r in rows})
    if len(ids) < n or n < 2:
        raise ValueError('Insufficient papers for grouped folds')
    random.Random(seed).shuffle(ids)
    return [set(ids[i::n]) for i in range(n)]


def choose_policy(metrics, candidates):
    """Maximize overall evidence F1, subject to textual F1 and recall safeguards.

    Fixed top-3 is always an eligible fallback. Tie-break by less expansion,
    fewer passages, and original policy order. Recall tolerance: 2 pp.
    """
    base = metrics[0]
    if base['text_gold_f1'] is None:
        raise ValueError('Calibration requires textual gold')
    eligible = [i for i,m in enumerate(metrics)
                if m['text_gold_f1'] >= base['text_gold_f1']-1e-12
                and m['text_evidence_recall'] >= base['text_evidence_recall']-0.02-1e-12]
    i = max(eligible, key=lambda i: (metrics[i]['evidence_f1'], -metrics[i]['expansion_rate'],
                                    -metrics[i]['mean_passages'], -i))
    return i, candidates[i]


def calibrate(rows, *, n=5, seed=42):
    """Grouped out-of-fold evaluation of the selection procedure, then refit on all.

    The original reranker was already selected using these papers; this is not
    independent held-out evaluation of the entire retrieval pipeline.
    """
    candidates = policies()
    per_policy = [evaluate(rows, p) for p in candidates]
    full = [aggregate(r) for r in per_policy]
    folds = paper_folds(rows, n, seed)
    oof, baseline, fold_reports = [], [], []
    for held in folds:
        train_metrics = [aggregate([r for r in result if r['paper_id'] not in held]) for result in per_policy]
        i, policy = choose_policy(train_metrics, candidates)
        test = [r for r in per_policy[i] if r['paper_id'] in held]
        control = [r for r in per_policy[0] if r['paper_id'] in held]
        oof.extend(test)
        baseline.extend(control)
        fold_reports.append(dict(audit_papers=sorted(held), policy=asdict(policy),
                                 baseline=aggregate(control), selected=aggregate(test)))
    i, final = choose_policy(full, candidates)
    return dict(folds=fold_reports, out_of_fold=dict(baseline=aggregate(baseline), selected=aggregate(oof)),
                final_policy=asdict(final), final_fit_metrics=full[i],
                policy_grid=[dict(policy=asdict(p), metrics=m) for p,m in zip(candidates, full)]), oof
