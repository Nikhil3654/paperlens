import pytest
from src.evidence_acceptance import POLICIES, accepted_sources, filter_predictions, validate_sources
from scripts.evidence_acceptance import grouped_split, pick_candidate, eligible


def source(doc, rank, score):
    return {'doc_id': doc, 'retrieval_rank': rank, 'nli_score_uncalibrated': score,
            'verdict': 'SUPPORT', 'sentence_ids': [0]}


def test_rank_not_position():
    assert accepted_sources([source(2, 2, .99)], POLICIES[0]) == []


def test_later_gate():
    assert [s['doc_id'] for s in accepted_sources([source(1, 1, .8), source(2, 2, .8), source(3, 3, .9)], POLICIES[5])] == [1, 3]


def test_preserves_empty_and_ids():
    r = [{'claim_id': 1, 'sources': [source(1, 2, .99)]}, {'claim_id': 2, 'sources': []}]
    assert filter_predictions(r, POLICIES[0]) == [{'id': 1, 'evidence': {}}, {'id': 2, 'evidence': {}}]


def test_round_trip():
    r = [{'claim_id': 1, 'sources': [source(1, 1, .8), source(2, 3, .9)]}]
    validate_sources(r, filter_predictions(r, POLICIES[2]))


@pytest.mark.parametrize('score', [float('nan'), -1, 1.1, True])
def test_bad_score(score):
    r = [{'claim_id': 1, 'sources': [source(1, 1, score)]}]
    with pytest.raises(ValueError, match='score'):
        validate_sources(r, [{'id': 1, 'evidence': {'1': {'label': 'SUPPORT', 'sentences': [0]}}}])


def test_missing_source_rejected():
    with pytest.raises(ValueError, match='Missing detailed'):
        validate_sources([{'claim_id': 1, 'sources': []}], [{'id': 1, 'evidence': {'1': {'label': 'SUPPORT', 'sentences': [0]}}}])


def test_grouping_is_deterministic_and_transitive():
    claims = [{'id': i, 'claim': str(i), 'evidence': {str(i): []}, 'cited_doc_ids': [i]} for i in range(1, 11)]
    claims[1]['cited_doc_ids'] = [1, 2]
    claims[2]['cited_doc_ids'] = [2, 3]
    tune, check, count = grouped_split(claims)
    assert tune.isdisjoint(check) and tune | check == set(range(1, 11))
    assert {1, 2, 3} <= tune or {1, 2, 3} <= check
    assert count == 8
    assert grouped_split(claims) == (tune, check, count)


def metric(primary, secondary, recall):
    return {'abstract_rationalized_f1': primary, 'sentence_label_f1': secondary, 'abstract_rationalized_recall': recall}


def test_selection_has_recall_and_secondary_guardrails():
    base = metric(.5, .3, .4)
    assert not eligible(metric(.6, .31, .3), base)
    assert not eligible(metric(.6, .29, .4), base)
    assert pick_candidate({'top1': base, 'bad': metric(.7, .31, .2), 'good': metric(.55, .31, .39)}) == 'good'
    assert pick_candidate({'top1': base, 'bad': metric(.7, .31, .2)}) == 'top1'


def test_cli_writes_policy_and_scores_with_stub(tmp_path):
    import json
    from scripts.evidence_acceptance import main
    from scripts.evaluate_pipeline import write_jsonl
    from src.scifact import file_hash
    data, run, output = (tmp_path / n for n in ('data', 'run', 'output'))
    data.mkdir(); run.mkdir()
    corpus = [{'doc_id': i, 'abstract': ['sentence']} for i in range(1, 11)]
    claims = [{'id': i, 'claim': str(i), 'cited_doc_ids': [i],
               'evidence': {str(i): [{'label': 'SUPPORT', 'sentences': [0]}]}} for i in range(1, 11)]
    results = [{'claim_id': i, 'sources': [source(i, 1, .9)]} for i in range(1, 11)]
    write_jsonl(data / 'corpus.jsonl', corpus)
    write_jsonl(data / 'claims_train.jsonl', claims)
    write_jsonl(run / 'results.jsonl', results)
    write_jsonl(run / 'predictions.jsonl', filter_predictions(results, POLICIES[2]))
    (run / 'summary.json').write_text(json.dumps({'split': 'train', 'partial_run': False,
        'claims': 10, 'top_documents': 3, 'citation_sentences': 3, 'git_commit': 'mock',
        'sha256': {'corpus': file_hash(data / 'corpus.jsonl'), 'claims': file_hash(data / 'claims_train.jsonl')}}))
    evaluator = tmp_path / 'external' / 'evaluator' / 'eval.py'
    evaluator.parent.mkdir(parents=True)
    evaluator.write_text('''import argparse, json
p = argparse.ArgumentParser()
for arg in ('labels_file','preds_file','metrics_output_file'):
    p.add_argument('--' + arg)
p.add_argument('--verbose', action='store_true')
a = p.parse_args()
assert [json.loads(l)['id'] for l in open(a.labels_file)] == [json.loads(l)['id'] for l in open(a.preds_file)]
metrics = {f'{key}_{stat}': .5 for key in ('abstract_label_only','abstract_rationalized','sentence_selection','sentence_label') for stat in ('precision','recall','f1')}
open(a.metrics_output_file, 'w').write(json.dumps(metrics))
''')
    assert main(['--data', str(data), '--run', str(run), '--evaluator', str(evaluator), '--output', str(output)]) == 0
    report = json.loads((output / 'summary.json').read_text())
    assert report['selected_policy']['name'] == 'top1'
    assert report['tune_claims'] + report['check_claims'] == 10
    assert len(report['scores']['tune']) == 9
    assert set(report['scores']['check']) == {'top1'}
    assert (output / 'policy.json').is_file()
    assert (output / 'comparison.csv').is_file()
