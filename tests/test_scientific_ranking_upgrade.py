import pytest
from scripts.train_scientific_reranker import resolve_initial_model, should_stop

MANIFEST = {'initial_reranker': 'cross-encoder/ms-marco-MiniLM-L6-v2',
            'initial_reranker_revision': 'a' * 40}


def test_original_model_default():
    assert resolve_initial_model(MANIFEST) == (MANIFEST['initial_reranker'], 'a' * 40)


def test_pinned_alternative():
    assert resolve_initial_model(MANIFEST, 'BAAI/bge-reranker-base', 'b' * 40) == ('BAAI/bge-reranker-base', 'b' * 40)
    assert MANIFEST['initial_reranker_revision'] == 'a' * 40


@pytest.mark.parametrize('model,revision', [('BAAI/bge-reranker-base', None), (None, 'a' * 40), ('BAAI/bge-reranker-base', 'main'), ('../local', 'a' * 40), ('local', 'a' * 40)])
def test_invalid_model_override(model, revision):
    with pytest.raises(ValueError):
        resolve_initial_model(MANIFEST, model, revision)


def test_patience():
    assert not should_stop(0, 0, 2)
    assert not should_stop(2, 1, 2)
    assert should_stop(3, 1, 2)
    assert not should_stop(3, 3, 2)
    assert should_stop(2, 0, 2)
    assert not should_stop(8, 1, 0)
