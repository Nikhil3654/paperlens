"""Verified training inputs and unchanged QASPER evidence scoring."""
from collections import defaultdict
import hashlib
import json
import math
import random
from pathlib import Path

from src.qasper_evaluation import score_evidence, summarize
from src.qasper_pilot import DEFAULT_REVISION
from src.scientific_ranking_data import (PILOT_HASH, EMBEDDING_MODEL, EMBEDDING_REVISION,
                                         RERANKER_MODEL, RERANKER_REVISION)


def load_training_data(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    expected = dict(dataset='allenai/qasper', source_split='train', revision=DEFAULT_REVISION,
                    pilot_hash=PILOT_HASH, embedding_model=EMBEDDING_MODEL,
                    embedding_revision=EMBEDDING_REVISION, initial_reranker=RERANKER_MODEL,
                    initial_reranker_revision=RERANKER_REVISION, candidate_depth=20)
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected dataset or model provenance')
    splits = {k: set(manifest['splits'][k]) for k in ('train', 'validation', 'pilot')}
    if [len(splits[k]) for k in ('train', 'validation', 'pilot')] != [750, 88, 50] or len(set.union(*splits.values())) != 888:
        raise ValueError('Paper splits are not disjoint or complete')
    rows = {}
    for name in ('train', 'validation'):
        selected = set(manifest['selected'][name])
        if not selected or not selected <= splits[name] or (not manifest['smoke_run'] and selected != splits[name]):
            raise ValueError('Invalid selected paper IDs')
        path = root / f'{name}.jsonl'
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest['sha256'][path.name]:
            raise ValueError(f'Checksum mismatch: {path.name}')
        rows[name] = [json.loads(line) for line in data.splitlines() if line.strip()]
        if not rows[name] or any(r['paper_id'] not in selected for r in rows[name]):
            raise ValueError(f'Empty or out-of-scope {name} rows')
    train, validation = rows['train'], rows['validation']
    owners, labels = {}, defaultdict(set)
    for row in train:
        qid = row['question_id']
        if owners.setdefault(qid, row['paper_id']) != row['paper_id']:
            raise ValueError('Question ID crosses papers')
        if row['label'] not in (0, 1) or not row['question'].strip() or not row['text'].strip():
            raise ValueError('Invalid training pair')
        labels[qid, row['paragraph_id']].add(row['label'])
    if any(len(v) != 1 for v in labels.values()) or {r['label'] for r in train} != {0, 1}:
        raise ValueError('Conflicting or missing labels')
    seen = set(owners)
    for row in validation:
        qid = row['question_id']
        if qid in seen or not row['evidence'] or not row['question'].strip():
            raise ValueError('Duplicate, leaked or invalid validation question')
        seen.add(qid)
        candidates = row['candidates']
        if not 1 <= len(candidates) <= 20 or len({c['chunk_id'] for c in candidates}) != len(candidates):
            raise ValueError('Invalid validation candidate pool')
        if any(c['paper_id'] != row['paper_id'] or not c['text'].strip() or not isinstance(c['original_paragraph'], str) for c in candidates):
            raise ValueError('Invalid validation evidence scope')
    return manifest, train, validation


def positive_weight(train):
    positive = sum(r['label'] for r in train)
    negative = len(train) - positive
    if not positive or not negative:
        raise ValueError('Both classes required')
    return negative / positive


def evaluate_candidates(validation, predict, *, ks=(1, 3, 5, 20)):
    """Same frozen chunk pool and exact-text scorer; dedupe after top-k."""
    rows = []
    for row in validation:
        candidates = row['candidates']
        scores = list(predict([(row['question'], c['text']) for c in candidates]))
        if len(scores) != len(candidates) or not all(math.isfinite(float(s)) for s in scores):
            raise ValueError('Invalid ranking scores')
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
        ranked = [candidates[i] for i in order]
        result = {'question_id': row['question_id'], 'paper_id': row['paper_id'], 'scores': {}}
        for k in ks:
            evidence = list({c['paragraph_id']: c['original_paragraph'] for c in ranked[:k]}.values())
            result['scores'][str(k)] = score_evidence(evidence, row['evidence'])
        rows.append(result)
    return summarize(rows, ks), rows


def build_pairwise_examples(train, *, seed=42):
    """Pair positives with up to two hard negatives and one random negative.

    Pair only within one question and paper; keep deterministic order and never
    access validation annotations. Negatives remain weak labels.
    """
    groups = defaultdict(list)
    for row in train:
        groups[row['paper_id'], row['question_id']].append(row)
    rng = random.Random(seed)
    result = []
    for key in sorted(groups):
        rows = groups[key]
        if len({r['question'] for r in rows}) != 1:
            raise ValueError('Inconsistent question text')
        positives = sorted((r for r in rows if r['label'] == 1), key=lambda r: r['paragraph_id'])
        known = {r['paragraph_id'] for r in positives}
        negatives = [r for r in rows if r['label'] == 0]
        if any(r['paragraph_id'] in known for r in negatives):
            raise ValueError('Positive paragraph used as a negative')
        hard = sorted((r for r in negatives if r['kind'] == 'hard_negative'), key=lambda r: r['paragraph_id'])
        easy = sorted((r for r in negatives if r['kind'] == 'random_negative'), key=lambda r: r['paragraph_id'])
        for positive in positives:
            selected = rng.sample(hard, min(2, len(hard))) + rng.sample(easy, min(1, len(easy)))
            for negative in selected:
                result.append(dict(question=positive['question'], positive=positive['text'], negative=negative['text']))
    if not result:
        raise ValueError('No valid pairwise training examples')
    return result
