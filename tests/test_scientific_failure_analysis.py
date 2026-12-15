import pytest
from src.scientific_failure_analysis import coverage, diagnose, paired_paper_bootstrap


def test_coverage_separate_references():
    assert coverage(['a'],[['a','b'],['c']])==.5
    assert coverage([], [[]]) is None
    assert diagnose([],['a'],[],[['a']])['diagnostic']=='gold_only_in_deeper_pool'
    assert diagnose(['a'],['a'],[],[['a']])['diagnostic']=='selection_miss'
    assert diagnose([],['a'],['a'],[['a']])['diagnostic']=='complete_reference_coverage'


def test_paired_bootstrap():
    a=[dict(paper_id='p',question_id='q',f1=.2),dict(paper_id='q',question_id='r',f1=.3)]
    b=[{**r,'f1':r['f1']+.1} for r in a]
    out=paired_paper_bootstrap(a,b,'f1',draws=100)
    assert out['delta']==pytest.approx(.1)
    assert out['low']==pytest.approx(.1)
    with pytest.raises(ValueError): paired_paper_bootstrap(a,b[:1],'f1')
