"""QASPER-compatible answer scoring and separate full/text evidence metrics."""
import re
import string
from collections import Counter
from statistics import mean

from src.qasper_evaluation import score_evidence, paragraph_f1


def normalize_answer(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def token_f1(prediction, reference):
    p, r = normalize_answer(prediction).split(), normalize_answer(reference).split()
    overlap = sum((Counter(p) & Counter(r)).values())
    # QASPER gives zero even if both normalized strings are empty.
    return 2 * overlap / (len(p) + len(r)) if overlap else 0.0


def references_for(row):
    result = []
    for annotation in row['answers']['answer']:
        evidence = annotation['evidence']
        if annotation['unanswerable']:
            answer, kind, evidence = 'Unanswerable', 'none', []
        elif annotation['extractive_spans']:
            answer, kind = ', '.join(annotation['extractive_spans']), 'extractive'
        elif annotation['free_form_answer']:
            answer, kind = annotation['free_form_answer'], 'abstractive'
        elif annotation['yes_no'] is not None:
            answer, kind = ('Yes' if annotation['yes_no'] else 'No'), 'boolean'
        else:
            raise ValueError('Missing answer annotation')
        result.append(dict(answer=answer, type=kind, evidence=evidence))
    if not result:
        raise ValueError('Missing references')
    return result


def text_references(refs):
    return [[p for p in r['evidence'] if 'FLOAT SELECTED' not in p] for r in refs]


def score_prediction(answer, evidence, refs):
    # Same independent maxima and stable tie-breaking as official evaluator.
    scores = [(token_f1(answer, r['answer']), r['type']) for r in refs]
    f1, kind = max(scores, key=lambda item: item[0])
    text = score_evidence(evidence, text_references(refs))
    unanswerable = all(r['type'] == 'none' for r in refs)
    answerable = all(r['type'] != 'none' for r in refs)
    abstained = normalize_answer(answer) == 'unanswerable'
    return dict(answer_f1=f1, answer_type=kind,
                exact_match=any(normalize_answer(answer) == normalize_answer(r['answer']) for r in refs),
                evidence_f1=max(paragraph_f1(evidence, r['evidence']) for r in refs),
                text_evidence_f1=text['f1'], text_recall=text['recall'],
                text_hit=text['hit'], has_text_gold=text['has_text_gold'],
                abstained=abstained, answerability_correct=(abstained == unanswerable)
                if unanswerable or answerable else None)


def summarize(rows):
    if not rows:
        raise ValueError('Empty benchmark')
    def average(key, subset=rows):
        values = [r[key] for r in subset if r[key] is not None]
        return mean(values) if values else None
    text = [r for r in rows if r['has_text_gold']]
    return dict(questions=len(rows), answer_f1=average('answer_f1'),
                answer_f1_by_type={k: average('answer_f1', [r for r in rows if r['answer_type']==k])
                                   for k in ('extractive','abstractive','boolean','none')},
                exact_match=average('exact_match'), evidence_f1=average('evidence_f1'),
                text_evidence_f1=average('text_evidence_f1'),
                text_gold_f1=average('text_evidence_f1', text), text_recall=average('text_recall', text),
                text_hit=average('text_hit', text), abstention_rate=average('abstained'),
                answerability_accuracy=average('answerability_correct'),
                mean_answer_seconds=average('answer_seconds'))
