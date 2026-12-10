import pytest
from scripts.evaluate_scientific_pipeline import retrieve_pools
from src.scientific_ranking_training import evaluate_candidates


def fixture():
    chunks = [dict(chunk_id=str(i), paper_id='p', paragraph_id=str(i), text=t, original_paragraph=t) for i,t in enumerate(['negative','positive','other'])]
    q = dict(question_id='q', paper_id='p', question='question', evidence=[['positive']], candidates=[])
    return [('p', chunks, [q])]


def test_gold_not_sent_to_ranker_and_coverage_preserved():
    def rank(q, chunks):
        assert q == ['question']
        assert all('original_paragraph' not in c for c in chunks)
        return [[{**c, 'search_score': 3-i} for i,c in enumerate(chunks)]]
    pool = retrieve_pools(fixture(), rank, 2)
    before, _ = evaluate_candidates(pool, lambda pairs: [2,1], ks=(1,2))
    after, _ = evaluate_candidates(pool, lambda pairs: [1,2], ks=(1,2))
    assert before['at_1']['evidence_f1'] == 0
    assert after['at_1']['evidence_f1'] == 1
    assert before['at_2'] == after['at_2']


def test_incomplete_ranking_rejected():
    with pytest.raises(ValueError, match='every source chunk'):
        retrieve_pools(fixture(), lambda q,c: [[{**c[0], 'search_score': 1}]], 2)
