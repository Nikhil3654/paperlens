import math
import pytest
from src.scientific_evidence_selection import (Policy, rank_candidates, select, evaluate, aggregate,
                                                paper_folds, calibrate, choose_policy)
from src.scientific_ranking_training import evaluate_candidates


def chunk(i, paragraph, logit):
    return dict(chunk_id=str(i), paragraph_id=paragraph, original_paragraph=paragraph, text=paragraph, logit=logit)


def test_fixed_parity_and_unique_budget():
    ranked = [chunk(0,'a',5), chunk(1,'a',4), chunk(2,'b',3), chunk(3,'c',2)]
    row = dict(question_id='q', paper_id='p', question='?', evidence=[['a','b']], candidates=ranked,
               ranked20=ranked, ranked40=ranked)
    old, _ = evaluate_candidates([row], lambda pairs:[5,4,3,2], ks=(3,))
    new = aggregate(evaluate([row], Policy('fixed',3)))
    assert old['at_3']['evidence_f1'] == new['evidence_f1'] == 1
    assert [c['paragraph_id'] for c in select(ranked,ranked,Policy('unique',3))[0]] == ['a','b','c']


def test_threshold_abstains_and_gap_limits():
    ranked = [chunk(0,'a',3),chunk(1,'b',2),chunk(2,'c',-2)]
    assert select(ranked,ranked,Policy('threshold',3,4)) == ([],20)
    assert len(select(ranked,ranked,Policy('gap',5,-6,1))[0]) == 2


def test_expand_only_when_weak_and_more_candidates():
    a = [chunk(0,'a',-2)]
    b = [chunk(1,'b',4),*a]
    chosen, depth = select(a,b,Policy('expand',3,0,2))
    assert depth == 40 and chosen == b[:1]
    assert select(a,a,Policy('expand',3,0,2)) == ([],20)
    c = [chunk(2,'c',4),chunk(3,'d',3)]
    assert select(c,b,Policy('expand',3,0,2))[1] == 20


def test_ranker_only_receives_question_text_and_stable_ties():
    candidates = [chunk(0,'a',0),chunk(1,'b',0)]
    def predict(pairs):
        assert pairs == [('q','a'),('q','b')]
        return [1,1]
    assert [r['retrieval_rank'] for r in rank_candidates('q',candidates,predict)] == [1,2]
    with pytest.raises(ValueError): rank_candidates('q',candidates,lambda p:[math.nan,0])
    with pytest.raises(ValueError): rank_candidates('q',candidates,lambda p:[0])


def test_empty_evidence_not_equated_to_answerability():
    row = dict(question_id='q',paper_id='p',evidence=[[]],ranked20=[],ranked40=[])
    metrics = aggregate(evaluate([row],Policy('fixed')))
    assert metrics['evidence_f1'] == 1 and metrics['text_evidence_recall'] is None
    assert metrics['empty_rate'] == 1
    assert 'unanswerable' not in metrics


def test_grouped_calibration_and_recall_guard():
    rows = []
    for i in range(10):
        for j in range(2):
            ranked = [chunk(0,'good',5),chunk(1,'bad',-5)]
            rows.append(dict(question_id=f'{i}-{j}',paper_id=str(i),evidence=[['good']],ranked20=ranked,ranked40=ranked))
    folds = paper_folds(rows)
    assert len(set.union(*folds)) == 10 and sum(map(len,folds)) == 10
    result, oof = calibrate(rows)
    assert len(oof) == len(rows) and len({r['question_id'] for r in oof}) == len(rows)
    assert result['out_of_fold']['selected']['evidence_f1'] == 1
    base = dict(evidence_f1=.5,text_gold_f1=.5,text_evidence_recall=.6,expansion_rate=0,mean_passages=3)
    bad = dict(base,evidence_f1=.9,text_evidence_recall=.5)
    assert choose_policy([base,bad],[Policy('fixed'),Policy('gap')])[0] == 0


def test_selected_checkpoint_provenance(tmp_path):
    import hashlib
    from scripts.calibrate_scientific_evidence import verify_selection
    from src.scientific_ranking_data import EMBEDDING_MODEL, EMBEDDING_REVISION
    weights = tmp_path / 'model.safetensors'
    weights.write_bytes(b'fixture')
    manifest = dict(revision='rev',sha256={'train.jsonl':'a'})
    report = dict(initial_model='l12',initial_revision='r',best_epoch=4)
    selection = dict(dataset_revision='rev',data_sha256=manifest['sha256'],
                     retriever=dict(model=EMBEDDING_MODEL,revision=EMBEDDING_REVISION),
                     default_candidate_depth=20,experimental_answer_candidate_depth=40,
                     reranker=dict(model='l12',revision='r',epoch=4,weights_sha256=hashlib.sha256(b'fixture').hexdigest()))
    verify_selection(selection,manifest,report,tmp_path)
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint differs'):
        verify_selection(selection,manifest,report,tmp_path)
