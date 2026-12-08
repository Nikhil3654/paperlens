"""Paper-disjoint QASPER supervision and frozen retrieval candidates.

Training labels are weak chunk-level labels derived from paragraph annotations.
Validation uses untouched exact-text references, not normalized training labels.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter

from src.qasper_evaluation import extract_questions, raw_paragraphs, _qas_items
from src.qasper_pilot import build_corpus, _normalise_text, _serialize, sha256_bytes

PILOT_HASH = '05205eed60a04a8b26ab2fbf62df2325e15e1e58552fd819f01b85439ec279bc'
EMBEDDING_MODEL = 'BAAI/bge-small-en-v1.5'
EMBEDDING_REVISION = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
RERANKER_MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
RERANKER_REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'


def split_papers(rows, *, pilot_count=50, validation_count=88, seed=42):
    ids = [str(row['id']) for row in rows]
    if len(set(ids)) != len(ids) or any(not p.strip() for p in ids):
        raise ValueError('Missing or duplicate paper IDs')
    if pilot_count < 1 or validation_count < 1 or len(ids) <= pilot_count + validation_count:
        raise ValueError('Not enough papers for disjoint splits')
    pilot = sorted(ids)[:pilot_count]
    remaining = sorted(set(ids) - set(pilot), key=lambda p: (hashlib.sha256(f'{seed}:{p}'.encode()).hexdigest(), p))
    return {'pilot': pilot, 'validation': remaining[:validation_count], 'train': remaining[validation_count:]}


def align_gold(question, raw):
    """Return positive positions, forbidden negatives, and alignment counts.

    All annotators contribute to the union. Ambiguous/unresolved text prevents
    training on that question; it does NOT remove it from internal validation.
    """
    positives, forbidden = set(), set()
    counts = Counter()
    for group in question.evidence:
        for text in group:
            exact = {key for key, value in raw.items() if value == text}
            norm = _normalise_text(text)
            normalized = {key for key, value in raw.items() if norm and _normalise_text(value) == norm}
            forbidden.update(normalized)
            if exact:
                positives.update(exact)
                counts['exact'] += 1
            elif len(normalized) == 1:
                positives.update(normalized)
                counts['normalized_unique'] += 1
            else:
                counts['unresolved'] += 1
    return positives, forbidden | positives, counts


def position(chunk):
    return chunk['section_index'], chunk['paragraph_index']


def training_pairs(question, ranked, raw, *, seed=42, hard_count=4, random_count=2):
    """One highest-scoring chunk per paragraph; never use known positives as negatives."""
    if hard_count < 1 or random_count < 0:
        raise ValueError('Invalid negative counts')
    positives, forbidden, counts = align_gold(question, raw)
    if not positives or counts['unresolved']:
        return [], counts, 'unresolved' if counts['unresolved'] else 'no_text_gold'
    unique = {}
    for chunk in ranked:
        if chunk['paper_id'] != question.paper_id:
            raise ValueError('Out-of-scope chunk')
        unique.setdefault(position(chunk), chunk)
    pos = [chunk for key, chunk in unique.items() if key in positives]
    if len(pos) != len(positives):
        raise ValueError('Missing positive paragraph in full ranked paper')
    # Hard negatives only from the first 20 retrieval candidates (chunk budget).
    hard = []
    seen = set()
    for chunk in ranked[:20]:
        key = position(chunk)
        if key not in forbidden and key not in seen:
            hard.append(chunk)
            seen.add(key)
            if len(hard) == hard_count:
                break
    remaining = [chunk for key, chunk in unique.items() if key not in forbidden and key not in seen]
    rng = random.Random(f'{seed}:{question.question_id}')
    random_neg = rng.sample(remaining, min(random_count, len(remaining)))
    if not hard and not random_neg:
        return [], counts, 'no_negatives'
    pairs = []
    for kind, label, chunks in [('positive', 1, pos), ('hard_negative', 0, hard), ('random_negative', 0, random_neg)]:
        for chunk in chunks:
            pairs.append({'paper_id': question.paper_id, 'question_id': question.question_id,
                          'question': question.question, 'chunk_id': chunk['chunk_id'],
                          'paragraph_id': chunk['paragraph_id'], 'text': chunk['text'],
                          'label': label, 'kind': kind})
    return pairs, counts, 'included'


def validation_example(question, ranked, raw):
    """Frozen top-20 candidate pool with exact reference strings for scoring only."""
    candidates = []
    for chunk in ranked[:20]:
        if chunk['paper_id'] != question.paper_id:
            raise ValueError('Out-of-scope chunk')
        candidates.append({**chunk, 'original_paragraph': raw[position(chunk)]})
    return {'paper_id': question.paper_id, 'question_id': question.question_id,
            'question': question.question, 'evidence': question.evidence, 'candidates': candidates}


def validate_pinned_pilot(rows):
    if len(rows) != 888:
        raise ValueError(f'Expected 888 QASPER training papers, got {len(rows)}')
    corpus = build_corpus(rows, limit=50)
    if sha256_bytes(_serialize(corpus)) != PILOT_HASH:
        raise ValueError('Original 50-paper pilot hash mismatch')


def process_paper(row, split, rank_questions, *, seed=42):
    """rank_questions receives only questions and source chunks, never gold labels."""
    if split not in ('train', 'validation'):
        raise ValueError('Pilot or official held-out data cannot enter this pipeline')
    counts = Counter(papers=1)
    if not _qas_items(row.get('qas')):
        return [], counts
    questions = extract_questions([row], {str(row['id'])})
    chunks = build_corpus([row], limit=1)['chunks']
    raw = raw_paragraphs(row)
    rankings = rank_questions([q.question for q in questions], chunks)
    if len(rankings) != len(questions):
        raise ValueError('Missing query rankings')
    output = []
    for question, ranked in zip(questions, rankings):
        counts['questions'] += 1
        if len(ranked) != len(chunks) or {c['chunk_id'] for c in ranked} != {c['chunk_id'] for c in chunks}:
            raise ValueError('Ranking must contain all original chunks exactly once')
        if split == 'validation':
            output.append(validation_example(question, ranked, raw))
            counts['validation_questions'] += 1
        else:
            pairs, alignment, reason = training_pairs(question, ranked, raw, seed=seed)
            counts.update({f'alignment_{k}': v for k, v in alignment.items()})
            counts[f'questions_{reason}'] += 1
            counts.update({f'pairs_{k}': v for k, v in Counter(p['kind'] for p in pairs).items()})
            output.extend(pairs)
    return output, counts
