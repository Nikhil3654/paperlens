import pytest

from scripts.retrieval import build_corpus, evidence_ids, evaluate, score_ranking, tokenize


def sample_corpus():
    return [
        {"doc_id": 3, "title": "Neural networks", "abstract": ["Learning with gradients"]},
        {"doc_id": 1, "title": "Low rank adaptation", "abstract": ["Freeze pretrained weights"]},
        {"doc_id": 2, "title": "Document search", "abstract": ["Retrieve relevant text"]},
    ]


def test_tokenization_is_deterministic():
    assert tokenize("LoRA: Low-Rank 2.0") == ["lora", "low", "rank", "2", "0"]


def test_corpus_ids_sorted_and_aligned():
    ids, tokens = build_corpus(sample_corpus())
    assert ids == [1, 2, 3]
    assert tokens[0][0:3] == ["low", "rank", "adaptation"]


def test_gold_ids_use_annotated_evidence_not_citations():
    claim = {"cited_doc_ids": [3], "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}}
    assert evidence_ids(claim) == {1}


def test_recall_uses_all_gold_documents():
    scores = score_ranking([1, 3, 2], {1, 2}, 10)
    assert scores["recall_at_10"] == 1.0
    assert scores["mrr_at_10"] == 1.0


def test_no_relevant_document_has_zero_scores():
    scores = score_ranking([2, 3], {1}, 10)
    assert scores["recall_at_10"] == scores["ndcg_at_10"] == scores["mrr_at_10"] == 0


def test_unannotated_claims_are_skipped_not_labeled_negative():
    claims = [
        {"id": 1, "claim": "freeze pretrained weights", "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "claim": "unannotated", "evidence": {}, "cited_doc_ids": [3]},
    ]
    result = evaluate(sample_corpus(), claims)
    assert result["summary"]["evaluated_claims"] == 1
    assert result["summary"]["unannotated_claims_skipped"] == 1
    assert result["details"][0]["retrieved_document_ids"][0] == 1


def test_empty_gold_rejected():
    with pytest.raises(ValueError):
        score_ranking([1], set())


def test_reciprocal_rank_fusion_prioritizes_agreement():
    from scripts.retrieval import reciprocal_rank_fusion
    assert reciprocal_rank_fusion([1, 2, 3], [2, 3, 4])[0] == 2


def test_dense_method_uses_same_gold_and_scoring(monkeypatch, tmp_path):
    import scripts.retrieval as retrieval
    monkeypatch.setattr(retrieval, "dense_rankings", lambda corpus, claims, cache_dir: {1: [1, 2, 3]})
    claims = [{"id": 1, "claim": "adapting weights", "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}}]
    result = retrieval.evaluate(sample_corpus(), claims, method="dense", cache_dir=tmp_path)
    assert result["summary"]["hit_at_10"] == 1.0
    assert result["details"][0]["retrieved_document_ids"][0] == 1


def test_hybrid_rejects_unannotated_queries_before_embedding(monkeypatch, tmp_path):
    import scripts.retrieval as retrieval
    def fake_dense(corpus, claims, cache_dir):
        assert len(claims) == 1
        return {1: [1, 2, 3]}
    monkeypatch.setattr(retrieval, "dense_rankings", fake_dense)
    claims = [{"id": 1, "claim": "freeze pretrained weights", "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}},
              {"id": 2, "claim": "no evidence", "evidence": {}}]
    result = retrieval.evaluate(sample_corpus(), claims, method="hybrid", cache_dir=tmp_path)
    assert result["summary"]["evaluated_claims"] == 1
    assert result["summary"]["unannotated_claims_skipped"] == 1
