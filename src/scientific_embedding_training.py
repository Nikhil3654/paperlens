"""Scientific bi-encoder supervision and full-paper retrieval validation."""
from collections import defaultdict
import math

from src.qasper_evaluation import extract_questions, raw_paragraphs, score_evidence, summarize
from src.qasper_pilot import build_corpus, _normalise_text
from src.scientific_ranking_data import validate_pinned_pilot, split_papers
from src.scientific_ranking_training import build_pairwise_examples

KS = (1, 3, 5, 10, 20)


def build_triplets(train, *, seed=42):
    """Use explicit same-question negatives, excluding identical known-positive text."""
    known = defaultdict(set)
    for row in train:
        if row['label'] == 1:
            known[row['paper_id'], row['question_id']].add(_normalise_text(row['text']))
    filtered = [r for r in train if r['label'] == 1 or
                _normalise_text(r['text']) not in known[r['paper_id'], r['question_id']]]
    return build_pairwise_examples(filtered, seed=seed)


def validation_papers(source_rows, manifest, validation):
    """Reconstruct every source chunk; verify saved questions against pinned data.

    The frozen top-20 pool is used only for epoch-zero parity diagnostics.
    """
    validate_pinned_pilot(source_rows)
    expected = split_papers(source_rows, seed=manifest['seed'])
    if any(set(expected[k]) != set(manifest['splits'][k]) for k in expected):
        raise ValueError('Manifest paper split differs from pinned source')
    selected = set(manifest['selected']['validation'])
    questions = extract_questions(source_rows, selected)
    saved = {r['question_id']: r for r in validation}
    if set(saved) != {q.question_id for q in questions}:
        raise ValueError('Validation question IDs differ from source')
    by_paper = defaultdict(list)
    for q in questions:
        row = saved[q.question_id]
        if (row['paper_id'] != q.paper_id or row['question'] != q.question or
                tuple(tuple(x) for x in row['evidence']) != q.evidence):
            raise ValueError('Validation question or gold reference differs from source')
        by_paper[q.paper_id].append(row)
    output = []
    for source in sorted(source_rows, key=lambda r: str(r['id'])):
        pid = str(source['id'])
        if pid not in by_paper:
            continue
        chunks = build_corpus([source], limit=1)['chunks']
        raw = raw_paragraphs(source)
        chunks = [{**c, 'original_paragraph': raw[c['section_index'], c['paragraph_index']]} for c in chunks]
        ids = {c['chunk_id']: c for c in chunks}
        for row in by_paper[pid]:
            if any(c['chunk_id'] not in ids or c['text'] != ids[c['chunk_id']]['text']
                   or c['original_paragraph'] != ids[c['chunk_id']]['original_paragraph']
                   for c in row['candidates']):
                raise ValueError('Frozen candidate differs from source')
        output.append((pid, chunks, by_paper[pid]))
    return output


def evaluate_retrieval(papers, rank, *, ks=KS):
    """Rank all chunks of each paper without labels, then score exact paragraphs."""
    results = []
    same_set = same_order = 0
    for pid, chunks, questions in papers:
        ids = {c['chunk_id']: c for c in chunks}
        # Deliberately strip original paragraph and gold annotations from rank inputs.
        inputs = [{k: v for k, v in c.items() if k != 'original_paragraph'} for c in chunks]
        rankings = rank([q['question'] for q in questions], inputs)
        if len(rankings) != len(questions):
            raise ValueError('Missing question rankings')
        for q, ranked in zip(questions, rankings):
            order = [c['chunk_id'] for c in ranked]
            if len(order) != len(ids) or set(order) != set(ids):
                raise ValueError('Evaluation must rank every paper chunk once')
            if any(c.get('paper_id') != pid or not math.isfinite(float(c['search_score'])) for c in ranked):
                raise ValueError('Invalid retrieval result')
            pool = [ids[i] for i in order[:max(ks)]]
            old = [c['chunk_id'] for c in q['candidates']]
            new = order[:20]
            same_set += set(old) == set(new)
            same_order += old == new
            result = dict(paper_id=pid, question_id=q['question_id'],
                          candidate_ids=order[:max(ks)], scores={})
            for k in ks:
                predicted = list({c['paragraph_id']: c['original_paragraph'] for c in pool[:k]}.values())
                result['scores'][str(k)] = score_evidence(predicted, q['evidence'])
            results.append(result)
    if not results:
        raise ValueError('No validation questions')
    return summarize(results, ks), results, dict(questions=len(results), same_top20_set=same_set, same_top20_order=same_order)


def cosine_triplet_loss(questions, positives, negatives, margin=0.2):
    """max(0, margin + cos(q,n) - cos(q,p)), averaged over explicit triplets."""
    import torch
    import torch.nn.functional as F
    q, p, n = (F.normalize(x.float(), dim=-1) for x in (questions, positives, negatives))
    return torch.relu(margin + (q*n).sum(-1) - (q*p).sum(-1)).mean()
