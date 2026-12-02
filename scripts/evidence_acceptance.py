"""Train-only policy selection over saved pipeline results; no ML model loading."""
from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

from scripts.evaluate_pipeline import (validate_predictions, validate_run_summary,
    run_official, get_git_commit, write_jsonl)
from src.evidence_acceptance import POLICIES, filter_predictions, validate_sources
from src.scifact import file_hash, read_jsonl

PRIMARY = 'abstract_rationalized_f1'
SECONDARY = 'sentence_label_f1'
RECALL = 'abstract_rationalized_recall'
RECALL_FLOOR = .90


def grouped_split(claims, seed=42):
    """Group by shared cited/gold documents and identical normalized claim text.

    Gold metadata is used ONLY for grouping the evaluation data, not acceptance.
    This is a heuristic, not a guarantee of independent claims.
    """
    parent = list(range(len(claims)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, c in enumerate(claims):
        docs = {str(d) for d in c.get('cited_doc_ids', [])} | set(c.get('evidence') or {})
        keys = [('doc', d) for d in sorted(docs)]
        keys.append(('text', ' '.join(c['claim'].casefold().split())))
        for key in keys:
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i, c in enumerate(claims):
        groups.setdefault(root(i), []).append(c['id'])
    blocks = list(groups.values())
    random.Random(seed).shuffle(blocks)
    if len(blocks) < 2:
        raise ValueError('Need at least two independent claim groups')
    target = max(1, round(len(claims) * .30))
    check = set()
    for group in blocks[:-1]:
        if len(check) >= target:
            break
        check.update(group)
    tune = {c['id'] for c in claims} - check
    for name, ids in [('tune', tune), ('check', check)]:
        subset = [c for c in claims if c['id'] in ids]
        if not subset or not any(c.get('evidence') for c in subset):
            raise ValueError(f'{name} split has no annotated cases; cannot score')
    return tune, check, len(blocks)


def eligible(scores, baseline):
    return (scores[PRIMARY] > baseline[PRIMARY]
            and scores[SECONDARY] >= baseline[SECONDARY]
            and scores[RECALL] >= RECALL_FLOOR * baseline[RECALL])


def pick_candidate(scores):
    baseline = scores['top1']
    candidates = [name for name, s in scores.items() if name != 'top1' and eligible(s, baseline)]
    return max(candidates, key=lambda n: (scores[n][PRIMARY], scores[n][SECONDARY], n), default='top1')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/scifact'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--evaluator', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    data, run, output, evaluator = (p.resolve() for p in (args.data, args.run, args.output, args.evaluator))
    if output == run or output in run.parents:
        raise ValueError('Use a separate output directory to preserve original run')
    corpus_path, labels_path = data / 'corpus.jsonl', data / 'claims_train.jsonl'
    corpus, claims = list(read_jsonl(corpus_path)), list(read_jsonl(labels_path))
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    results, original = list(read_jsonl(run / 'results.jsonl')), list(read_jsonl(run / 'predictions.jsonl'))
    validate_run_summary(summary, claims, corpus_path, labels_path)
    if summary.get('top_documents') != 3 or summary.get('citation_sentences') != 3:
        raise ValueError('Expected the existing top-3, three-citation training run')
    validate_predictions(claims, corpus, original)
    validate_sources(results, original)
    if filter_predictions(results, POLICIES[2]) != original:
        raise ValueError('Top-3 policy must exactly reproduce saved predictions')
    tune, check, n_groups = grouped_split(claims)
    output.mkdir(parents=True, exist_ok=True)
    splits = {'tune': tune, 'check': check, 'full': tune | check}
    rows = []
    scores = {}
    for split, ids in splits.items():
        labels = [c for c in claims if c['id'] in ids]
        write_jsonl(output / f'{split}_labels.jsonl', labels)
    policies = {p.name: p for p in POLICIES}
    def score(split, name):
        ids = splits[split]
        predictions = filter_predictions([r for r in results if r['claim_id'] in ids], policies[name])
        pred_path = output / f'{split}_{name}_predictions.jsonl'
        write_jsonl(pred_path, predictions)
        metrics = run_official(evaluator, output / f'{split}_labels.jsonl', pred_path,
                               output / f'{split}_{name}_metrics.json')
        rows.append({'split': split, 'policy': name, 'claims': len(ids),
                     'claims_with_evidence': sum(bool(p['evidence']) for p in predictions),
                     'predicted_documents': sum(len(p['evidence']) for p in predictions), **metrics})
        print(split, name, f'rationalized F1={metrics[PRIMARY]:.4f}', flush=True)
        return metrics
    scores['tune'] = {p.name: score('tune', p.name) for p in POLICIES}
    candidate = pick_candidate(scores['tune'])
    # Check only the preselected candidate against the baseline; no second search.
    scores['check'] = {name: score('check', name) for name in dict.fromkeys(['top1', candidate])}
    chosen = candidate if candidate != 'top1' and eligible(scores['check'][candidate], scores['check']['top1']) else 'top1'
    scores['full'] = {name: score('full', name) for name in dict.fromkeys(['top1', 'top2', 'top3', chosen])}
    with (output / 'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    report = {
        'split': 'train', 'tune_claims': len(tune), 'check_claims': len(check), 'groups': n_groups,
        'seed': 42, 'recall_floor_relative_to_top1': RECALL_FLOOR,
        'candidate': candidate, 'selected_policy': asdict(policies[chosen]),
        'pipeline_git_commit': summary['git_commit'], 'dataset_sha256': summary['sha256'],
        'original_predictions_sha256': file_hash(run / 'predictions.jsonl'),
        'detailed_results_sha256': file_hash(run / 'results.jsonl'),
        'evaluator_git_commit': get_git_commit(evaluator), 'evaluator_sha256': file_hash(evaluator),
        'scores': scores, 'candidate_policies': [asdict(p) for p in POLICIES],
        'notes': ['Both subsets come from previously explored training data, not held-out dev.',
                  'Grouping by shared document IDs and identical text is heuristic.',
                  'NLI score thresholds are acceptance rules, not calibrated confidence.',
                  'Saved positive sources only: no recovery of previously rejected neutral documents.',
                  'Full-train scores are descriptive; not used to change the selected policy.',
                  'No new model inference; no evidence-consistency test in this experiment.'],
    }
    (output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    (output / 'policy.json').write_text(json.dumps(report['selected_policy'], indent=2)+'\n', encoding='utf-8')
    print('Selected provisional policy:', chosen)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
