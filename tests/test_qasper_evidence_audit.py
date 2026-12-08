import pytest
from scripts.audit_qasper_evidence import classify_reference, audit
from src.qasper_pilot import build_corpus


def test_alignment_categories():
    assert classify_reference('a b', ['a b']) == 'exact'
    assert classify_reference('a  b', ['a b']) == 'normalized_unique'
    assert classify_reference('a  b', ['a b','a\tb']) == 'normalized_ambiguous'
    assert classify_reference('a b', ['a b c']) == 'substring_of_paragraph'
    assert classify_reference('x', ['a b']) == 'unmatched'


def fixture():
    row = {'id':'p1','title':'Paper','abstract':'Abstract',
           'full_text':[{'section_name':'Methods','paragraphs':['A method.','Other text.']}],
           'qas':[{'question_id':'q1','question':'What method?',
                   'answers':[{'answer':{'evidence':['A method.','Missing.']}}]}]}
    scores = {str(k): {'has_text_gold':True,'hit':k==20,'recall':0.5 if k==20 else 0} for k in (3,5,20)}
    pred = {'question_id':'q1','paper_id':'p1','mode':'semantic', 'scores':scores,
            'predictions':{'3':['a','b'],'5':['a','b'],'20':['a','b','c']}}
    return build_corpus([row],1), [row], pred


def test_audit_ranking_and_alignment():
    corpus, rows, pred = fixture()
    report = audit(corpus,rows,[pred])
    assert report['alignment'] == {'exact':1,'unmatched':1}
    assert report['modes']['semantic']['miss_at_3_hit_at_20'] == 1
    assert report['modes']['semantic']['recall_improves_at_20_vs_5'] == 1
    assert report['modes']['semantic']['fewer_than_three_unique_paragraphs_at_3'] == 1
    assert 'Missing.' not in str(report)


def test_reject_duplicates_and_missing_depths():
    corpus, rows, pred = fixture()
    with pytest.raises(ValueError,match='duplicate'):
        audit(corpus,rows,[pred,pred])
    del pred['scores']['20']
    with pytest.raises(ValueError,match='--k'):
        audit(corpus,rows,[pred])
