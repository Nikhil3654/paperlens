from src.scientific_answer_evaluation import normalize_answer, token_f1, references_for, score_prediction
from src.answer_writer import write_brief_answer
from src.scientific_neural_reader import messages_for, clean_answer
import pytest


def test_qasper_normalization_and_duplicates():
    assert normalize_answer('The BERT, a Model!') == 'bert model'
    assert token_f1('x x y', 'x y y') == pytest.approx(2/3)
    assert token_f1('', '') == 0
    assert token_f1('Unanswerable','unanswerable') == 1


def test_reference_types_and_independent_maxima():
    rows=[dict(unanswerable=False,extractive_spans=[],free_form_answer='',yes_no=False,evidence=['p','FLOAT SELECTED: Figure']),
          dict(unanswerable=False,extractive_spans=['span','value'],free_form_answer='',yes_no=None,evidence=['q']),
          dict(unanswerable=True,extractive_spans=[],free_form_answer='',yes_no=None,evidence=['ignored'])]
    refs=references_for({'answers':{'answer':rows}})
    assert [r['answer'] for r in refs] == ['No','span, value','Unanswerable']
    score=score_prediction('No',['q'],refs)
    assert score['answer_f1']==score['evidence_f1']==1
    assert score['answerability_correct'] is None
    assert score_prediction('No',['p'],refs)['text_evidence_f1']==1
    assert score_prediction('No',['p'],refs)['evidence_f1']==pytest.approx(2/3)


def test_free_form_precedes_boolean():
    refs=references_for({'answers':{'answer':[dict(unanswerable=False,extractive_spans=[],free_form_answer='a method',yes_no=True,evidence=[])]}})
    assert refs[0]['type']=='abstractive'


def test_citation_free_writer_and_fallback():
    chunk={'text':'The model achieved accuracy.', 'paper_title':'Paper', 'page_number':1}
    assert write_brief_answer('model?', [chunk],include_citations=False)=='The model achieved accuracy.'
    assert '(Paper, page 1)' in write_brief_answer('model?', [chunk])
    assert write_brief_answer('zzz?', [chunk],include_citations=False)==chunk['text']


def test_neural_prompt_and_output():
    messages=messages_for('question',[{'text':'passage','original_paragraph':'not supplied','evidence':'secret'}])
    assert 'passage' in messages[-1]['content'] and 'secret' not in messages[-1]['content']
    assert clean_answer('<think>internal</think> No')=='No'
    assert clean_answer('unanswerable.')=='Unanswerable'
    with pytest.raises(ValueError): clean_answer('<think>unfinished')
