"""Audit training-pilot evidence alignment and ranking without altering scores."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.qasper_evaluation import extract_questions, validate_source
from src.qasper_pilot import DEFAULT_ROOT, load_corpus, load_hf_rows, read_local_rows, _normalise_text


def classify_reference(text, paragraphs):
    if text in paragraphs:
        return "exact"
    target = _normalise_text(text)
    if not target:
        return "empty"
    normalized = [_normalise_text(p) for p in paragraphs]
    matches = sum(target == p for p in normalized)
    if matches:
        return "normalized_unique" if matches == 1 else "normalized_ambiguous"
    if any(target in p for p in normalized):
        return "substring_of_paragraph"
    return "unmatched"


def audit(corpus, source_rows, predictions):
    raw, _ = validate_source(corpus, source_rows)
    questions = extract_questions(source_rows, set(raw))
    by_id = {q.question_id: q for q in questions}
    alignment = Counter()
    mismatches = []
    no_text = 0
    for q in questions:
        if not any(q.evidence):
            no_text += 1
        for a, group in enumerate(q.evidence):
            for r, text in enumerate(group):
                kind = classify_reference(text, list(raw[q.paper_id].values()))
                alignment[kind] += 1
                if kind != "exact":
                    mismatches.append(dict(paper_id=q.paper_id, question_id=q.question_id,
                                           annotation_index=a, reference_index=r, category=kind))
    modes = {}
    seen = set()
    for row in predictions:
        qid, mode = row['question_id'], row['mode']
        q = by_id.get(qid)
        if q is None or q.paper_id != row['paper_id'] or (mode, qid) in seen:
            raise ValueError('Unknown, out-of-scope or duplicate audit question')
        seen.add((mode, qid))
        c = modes.setdefault(mode, Counter())
        scores, ids = row['scores'], row['predictions']
        if not all(str(k) in scores and str(k) in ids for k in (3, 5, 20)):
            raise ValueError('Run evaluation with --k 3 5 20 first')
        c['questions'] += 1
        if len(ids['3']) < 3:
            c['fewer_than_three_unique_paragraphs_at_3'] += 1
        if scores['3']['has_text_gold']:
            c['text_gold_questions'] += 1
            if scores['3']['hit']:
                c['hit_at_3'] += 1
            elif scores['20']['hit']:
                c['miss_at_3_hit_at_20'] += 1
            else:
                c['miss_at_20'] += 1
            if scores['20']['recall'] > scores['5']['recall']:
                c['recall_improves_at_20_vs_5'] += 1
    for mode, counts in modes.items():
        if counts['questions'] != len(questions):
            raise ValueError(f'{mode}: audit requires all pilot questions')
    if not modes:
        raise ValueError('No prediction rows')
    return {'questions': len(questions), 'questions_without_text_gold': no_text,
            'alignment': dict(alignment), 'modes': {m:dict(c) for m,c in modes.items()},
            'mismatch_ids': mismatches,
            'note': 'Diagnostic only. Substring/normalized matches do not change official exact scores. Fewer than three unique paragraphs can reflect duplicates or a short result list.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--source', type=Path)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    corpus, manifest = load_corpus(args.root)
    rows = read_local_rows(args.source) if args.source else load_hf_rows(manifest['revision'])
    predictions = [json.loads(line) for line in args.predictions.read_text(encoding='utf-8').splitlines() if line.strip()]
    report = audit(corpus, rows, predictions)
    report['corpus_sha256'] = manifest['corpus_sha256']
    report['prediction_file'] = str(args.predictions)
    output = args.output or args.predictions.with_name('evidence_audit.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'mismatch_ids'}, indent=2))
    print(f'Saved audit: {output}')


if __name__ == '__main__':
    main()
