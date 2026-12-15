"""Coverage diagnostics, not causal labels or semantic entailment judgments."""
from collections import defaultdict
import random
from statistics import mean


def coverage(paragraphs, gold):
    gold = [set(r) for r in gold if r]
    if not gold:
        return None
    found = set(paragraphs)
    return max(len(found & r) / len(r) for r in gold)


def diagnose(ranked20, ranked40, selected, gold):
    c20, c40, chosen = [coverage(p, gold) for p in (ranked20, ranked40, selected)]
    if c40 is None:
        label = 'no_annotated_text'
    elif chosen == 1:
        label = 'complete_reference_coverage'
    elif c40 == 0:
        label = 'no_gold_in_top40'
    elif c20 == 0:
        label = 'gold_only_in_deeper_pool'
    elif chosen == 0:
        label = 'selection_miss'
    elif chosen < 1:
        label = 'partial_reference_coverage'
    else:
        label = 'complete_reference_coverage'
    return dict(pool20_coverage=c20, pool40_coverage=c40, selected_coverage=chosen,
                diagnostic=label)


def paired_paper_bootstrap(baseline, comparison, metric, draws=2000, seed=42):
    def keyed(rows):
        result = {(r['paper_id'], r['question_id']): r[metric] for r in rows}
        if len(result) != len(rows):
            raise ValueError('Duplicate prediction')
        return result
    a, b = keyed(baseline), keyed(comparison)
    if a.keys() != b.keys() or not a:
        raise ValueError('Unpaired predictions')
    groups = defaultdict(list)
    for key in sorted(a):
        groups[key[0]].append(b[key] - a[key])
    papers = sorted(groups)
    rng = random.Random(seed)
    estimates = sorted(mean(v for p in rng.choices(papers,k=len(papers)) for v in groups[p])
                       for _ in range(draws))
    return dict(delta=mean(b[k]-a[k] for k in a), low=estimates[int(.025*draws)],
                high=estimates[min(draws-1,int(.975*draws))], draws=draws, seed=seed)
