"""Label-free paper retrieval, depth-controlled ranking and exact-text evaluation."""
from collections import Counter
import math
import re
from statistics import mean

from src.qasper_evaluation import score_evidence
from src.scientific_evidence_selection import unique_paragraphs

DEPTHS = (20, 40, 80)
KS = (1, 3, 5, 10)
METHODS = ('dense', 'section_dense', 'hybrid')
TOKEN = re.compile(r"\w+(?:[-.]\w+)*", re.UNICODE)


def section_text(chunk):
    return f"Section: {chunk['section_name']}\n{chunk['text']}"


def bm25_orders(questions, chunks, k1=1.2, b=0.75):
    """One paper-local BM25 index; positive IDF and deterministic ties."""
    counts = [Counter(TOKEN.findall(section_text(c).lower())) for c in chunks]
    lengths = [sum(c.values()) for c in counts]
    avg = max(mean(lengths), 1)
    df = Counter(t for c in counts for t in c)
    n = len(chunks)
    result = []
    for question in questions:
        terms = set(TOKEN.findall(question.lower()))
        scores = []
        for c, length in zip(counts, lengths):
            score = sum(
                math.log1p((n-df[t]+0.5)/(df[t]+0.5)) *
                c[t]*(k1+1)/(c[t]+k1*(1-b+b*length/avg))
                for t in sorted(terms) if c[t]
            )
            scores.append(score)
        result.append([chunks[i]['chunk_id'] for i in sorted(
            range(n), key=lambda i: (-scores[i], i))])
    return result


def rrf(*orders, constant=60):
    if not orders or any(len(o) != len(set(o)) or set(o) != set(orders[0]) for o in orders):
        raise ValueError('Fusion requires complete rankings of the same unique chunks')
    scores = {cid: 0.0 for cid in orders[0]}
    for order in orders:
        for i, cid in enumerate(order, 1):
            scores[cid] += 1/(constant+i)
    tie = {cid: i for i, cid in enumerate(orders[0])}
    return sorted(scores, key=lambda cid: (-scores[cid], tie[cid]))


def build_paper_pools(pid, chunks, questions, rank):
    """Pass only question strings and unlabeled chunks to retrieval methods."""
    ids = {c['chunk_id']: c for c in chunks}
    if not ids or len(ids) != len(chunks) or any(c['paper_id'] != pid for c in chunks):
        raise ValueError('Invalid paper corpus')
    texts = [q['question'] for q in questions]
    raw = [{k: v for k, v in c.items() if k != 'original_paragraph'} for c in chunks]
    dense = rank(texts, raw)
    structured = rank(texts, [{**c, 'text': section_text(c)} for c in raw])
    sparse = bm25_orders(texts, chunks)
    if len(dense) != len(texts) or len(structured) != len(texts):
        raise ValueError('Missing rankings')
    output = []
    for q, d, s, b in zip(questions, dense, structured, sparse):
        if q['paper_id'] != pid:
            raise ValueError('Question outside paper scope')
        orders = [[c['chunk_id'] for c in ranked] for ranked in (d, s)]
        if any(len(o) != len(ids) or set(o) != set(ids) for o in orders):
            raise ValueError('Invalid retrieval ranking')
        output.append(dict(question_id=q['question_id'], paper_id=pid,
                           question=q['question'], orders=dict(dense=orders[0],
                           section_dense=orders[1], hybrid=rrf(orders[1], b)),
                           chunks=chunks))
    return output


def score_pool(row, methods, predict, depth=80):
    """Score each candidate once in the union, without reference annotations."""
    ids = {c['chunk_id']: c for c in row['chunks']}
    pool = list(dict.fromkeys(cid for method in methods
                            for cid in row['orders'][method][:depth]))
    scores = list(predict([(row['question'], ids[cid]['text']) for cid in pool]))
    if len(scores) != len(pool) or not all(math.isfinite(float(s)) for s in scores):
        raise ValueError('Invalid reranker output')
    return dict(zip(pool, map(float, scores)))


def ordered_ids(row, method, depth, scores=None):
    pool = row['orders'][method][:depth]
    if scores is None:
        return pool
    return sorted(pool, key=lambda cid: -scores[cid])  # stable retrieval-rank ties


def metrics_for(row, order, references, k=None, unique_first=False):
    chunks = {c['chunk_id']: c for c in row['chunks']}
    ranked = [chunks[cid] for cid in order]
    if k is None:
        selected = unique_paragraphs(ranked)
    elif unique_first:
        selected = unique_paragraphs(ranked)[:k]
    else:
        selected = unique_paragraphs(ranked[:k])
    return dict(question_id=row['question_id'], paper_id=row['paper_id'],
                paragraph_ids=[c['paragraph_id'] for c in selected],
                count=len(selected),
                **score_evidence([c['original_paragraph'] for c in selected], references))


def aggregate_metrics(rows):
    text = [r for r in rows if r['has_text_gold']]
    if not rows:
        raise ValueError('Missing evaluation rows')
    return dict(questions=len(rows), text_gold_questions=len(text),
                evidence_f1=mean(r['f1'] for r in rows),
                text_gold_f1=mean(r['f1'] for r in text) if text else None,
                text_recall=mean(r['recall'] for r in text) if text else None,
                text_hit=mean(r['hit'] for r in text) if text else None,
                mean_passages=mean(r['count'] for r in rows))
