import numpy as np
import pytest
from scripts.compare_qasper_models import CONFIGS, INSTRUCTION, ExperimentRetriever, validate_revisions
from scripts.evaluate_qasper import evaluate
from src.qasper_pilot import build_corpus, save_corpus


def paper(pid):
    return {'id': pid, 'title': 'Paper '+pid, 'abstract': 'Abstract '+pid,
            'full_text': [{'section_name': 'Methods', 'paragraphs': ['Evidence '+pid]}],
            'qas': [{'question_id': 'q'+pid, 'question': 'What evidence?',
                     'answers': [{'answer': {'evidence': ['Evidence '+pid]}}]}]}


def test_one_variable_changes():
    a,b,c,d = CONFIGS.values()
    assert a.embedding == b.embedding and a.reranker == b.reranker and b.query_prefix == INSTRUCTION
    assert b.embedding == c.embedding and b.query_prefix == c.query_prefix and b.reranker != c.reranker
    assert c.reranker == d.reranker and c.query_prefix == d.query_prefix and c.embedding != d.embedding


def test_revisions_must_be_immutable():
    assert validate_revisions({'a':'f'*40}, {'a'}) == {'a':'f'*40}
    with pytest.raises(ValueError):
        validate_revisions({'a':'main'}, {'a'})


def test_scoped_retrieval_and_original_query(tmp_path):
    rows = [paper('a'), paper('b')]
    corpus = build_corpus(rows, 2)
    save_corpus(corpus, tmp_path)
    calls = []
    class FakeEmbedder:
        def encode(self, texts, **kwargs):
            assert texts == [c['text'] for c in corpus['chunks']]
            return np.array([[i, 1] for i in range(len(texts))], dtype=np.float32)
    def search(query, chunks, model, index, top_k):
        assert query == INSTRUCTION+'What evidence?' and top_k == 20
        assert len({c['paper_id'] for c in chunks}) == 1
        assert len(chunks) == len(index)
        assert [corpus['chunks'][int(v[0])]['chunk_id'] for v in index] == [c['chunk_id'] for c in chunks]
        return chunks
    def rerank(query, candidates, model, top_k):
        assert query == 'What evidence?'
        calls.append(top_k)
        return candidates[::-1][:top_k]
    engine = ExperimentRetriever(corpus, CONFIGS['strong_reranker'], FakeEmbedder(), object(),
                                 lambda v: v, search, rerank)
    report, audit = evaluate(tmp_path, rows, modes=['semantic'], ks=[1,3,5,20], max_questions=0,
                             rerank=True, retrieve=engine, loaded_bundle=(corpus,None,None,None,True))
    assert report['modes']['semantic']['scores']['at_1']['evidence_f1'] == 1
    assert len(audit) == 2 and calls == [20,20]


def test_bad_vectors_fail():
    class Fake:
        def encode(self, texts, **kwargs):
            return [[float('nan')]]
    with pytest.raises(ValueError, match='Invalid'):
        ExperimentRetriever(build_corpus([paper('a')],1), CONFIGS['control'], Fake(), None,
                            lambda v:v, None, None)
