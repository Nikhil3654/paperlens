import json
import hashlib

import pytest

from src.qasper_evaluation import GoldQuestion
from src.scientific_ranking_data import align_gold, split_papers, training_pairs, validation_example, process_paper
from scripts.prepare_scientific_ranking import write_dataset


def paper(pid):
    return {'id': pid, 'title': 'Title', 'abstract': 'Abstract.',
            'full_text': {'section_name': ['Methods'], 'paragraphs': [['Gold  passage.', 'Other positive.', 'Negative one.', 'Negative two.']]},
            'qas': [{'question_id': f'q-{pid}', 'question': 'What?', 'answers': [
                {'answer': {'evidence': ['Gold passage.']}}, {'answer': {'evidence': ['Other positive.']}}]}]}


def rank(questions, chunks):
    return [list(reversed(chunks)) for _ in questions]


def test_paper_split_is_disjoint_and_deterministic():
    rows = [{'id': f'{i:04d}'} for i in range(888)]
    s = split_papers(rows)
    assert [len(s[k]) for k in ('pilot', 'validation', 'train')] == [50, 88, 750]
    assert s == split_papers(list(reversed(rows)))
    assert sum(len(v) for v in s.values()) == len(set().union(*map(set, s.values()))) == 888
    assert s['pilot'] == [f'{i:04d}' for i in range(50)]


def test_all_annotations_protected_and_normalization_unique():
    q = GoldQuestion('q', 'p', 'What?', (('Gold passage.',), ('Other positive.',)))
    raw = {(1,1): 'Gold  passage.', (1,2): 'Other positive.', (1,3): 'Negative.'}
    pos, excluded, counts = align_gold(q, raw)
    assert pos == excluded == {(1,1), (1,2)}
    assert counts == {'normalized_unique': 1, 'exact': 1}


def test_training_pairs_use_only_same_paper_and_known_positives_are_never_negatives():
    examples, counts = process_paper(paper('p'), 'train', rank)
    assert counts['questions_included'] == 1
    assert {p['text'] for p in examples if p['label']} == {'Gold passage.', 'Other positive.'}
    assert not ({p['paragraph_id'] for p in examples if p['label']} & {p['paragraph_id'] for p in examples if not p['label']})
    assert {p['paper_id'] for p in examples} == {'p'}
    assert counts['pairs_hard_negative'] == 3


def test_unresolved_annotation_excludes_training_not_validation():
    p = paper('p')
    p['qas'][0]['answers'][0]['answer']['evidence'] = ['Not present.']
    examples, counts = process_paper(p, 'train', rank)
    assert examples == [] and counts['questions_unresolved'] == 1
    val, counts = process_paper(p, 'validation', rank)
    assert len(val) == 1 and val[0]['evidence'][0] == ('Not present.',)
    assert any(c['original_paragraph'] == 'Gold  passage.' for c in val[0]['candidates'])


def test_ambiguous_normalized_alignment_is_unresolved():
    q = GoldQuestion('q', 'p', 'What?', (('Gold passage.',),))
    pos, forbidden, counts = align_gold(q, {(1,1): 'Gold  passage.', (1,2): 'Gold\tpassage.'})
    assert not pos and len(forbidden) == 2 and counts['unresolved'] == 1


def test_validation_never_injects_gold_and_preserves_empty_evidence():
    p = paper('p')
    p['qas'][0]['answers'] = [{'answer': {'evidence': []}}]
    val, counts = process_paper(p, 'validation', rank)
    assert val[0]['evidence'] == ((),)
    assert 'label' not in val[0]['candidates'][0]
    assert val[0]['candidates'][0]['text'] == 'Negative two.'
    with pytest.raises(ValueError, match='held-out'):
        process_paper(p, 'pilot', rank)


def test_bad_rank_rejected():
    with pytest.raises(ValueError, match='exactly once'):
        process_paper(paper('p'), 'train', lambda qs, cs: [cs[:-1]])


def test_dataset_manifest_and_no_overwrite(tmp_path, monkeypatch):
    import scripts.prepare_scientific_ranking as prep
    monkeypatch.setattr(prep, 'validate_pinned_pilot', lambda rows: None)
    monkeypatch.setattr(prep, 'split_papers', lambda rows, seed: {'pilot': ['a'], 'train': ['b'], 'validation': ['c']})
    root = tmp_path / 'dataset'
    m = write_dataset([paper(p) for p in 'abc'], rank, root)
    for filename, checksum in m['sha256'].items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == checksum
    assert {json.loads(line)['paper_id'] for line in (root / 'train.jsonl').read_text().splitlines()} == {'b'}
    assert {json.loads(line)['paper_id'] for line in (root / 'validation.jsonl').read_text().splitlines()} == {'c'}
    with pytest.raises(FileExistsError):
        write_dataset([paper(p) for p in 'abc'], rank, root)
