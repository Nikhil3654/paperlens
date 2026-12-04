"""Offline QASPER evaluation checks; no model weights or dataset downloads."""
import json

import pytest

from src.qasper_evaluation import (
    _annotation_evidence, extract_questions, gold_coverage,
    paragraph_f1, predictions_for_results, raw_paragraphs,
    score_evidence, summarize, validate_source,
)
from src.qasper_pilot import build_corpus, save_corpus
from scripts.evaluate_qasper import evaluate, select_balanced_questions


def fixture_paper(paper_id="p1"):
    return {
        "id": paper_id, "title": f"Paper {paper_id}", "abstract": "One abstract.",
        "full_text": {"section_name": ["Methods", "Results"],
                      "paragraphs": [["A method has   multiple spaces.", "Second method paragraph."],
                                     ["Model improves accuracy."]]},
        "qas": {"question_id": [f"q-{paper_id}-1", f"q-{paper_id}-2"],
                "question": ["What is the method?", "Is it answerable?"],
                "answers": [
                    [
                        {"annotation_id": "ann1", "answer": {"evidence": ["A method has   multiple spaces."]}},
                        {"annotation_id": "ann2", "answer": {"evidence": ["Second method paragraph."]}},
                    ],
                    [{"answer": {"evidence": ["FLOAT SELECTED: table_1"], "unanswerable": False}}]
                ]}
    }


def test_question_extraction_keeps_annotators_separate_and_ignores_floats():
    questions = extract_questions([fixture_paper()], {"p1"})
    assert len(questions) == 2
    assert questions[0].evidence == (("A method has   multiple spaces.",), ("Second method paragraph.",))
    assert questions[1].evidence == ((),)


def test_list_qas_and_nested_hf_answer_schema():
    row = fixture_paper()
    row["qas"] = [{"question_id": "qa", "question": "What?", "answers":
                   {"answer": {"evidence": [["First"], ["Second"]]}}}]
    q = extract_questions([row], {"p1"})
    assert q[0].evidence == (("First",), ("Second",))
    assert _annotation_evidence({"evidence": []}) == [()]
    with pytest.raises(ValueError, match="evidence"):
        _annotation_evidence({"answer": [{"unanswerable": False}]})


def test_evidence_f1_matches_official_formula_and_max_reference():
    assert paragraph_f1([], []) == 1.0
    assert paragraph_f1(["a"], []) == 0.0
    assert paragraph_f1(["a", "b", "c"], ["a", "b"]) == pytest.approx(0.8)
    scores = score_evidence(["a", "b"], (("z",), ("a", "b")))
    assert scores["f1"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["hit"] is True
    assert score_evidence([], ((),))["f1"] == 1.0
    assert score_evidence(["a"], ((),))["f1"] == 0.0


def test_corpus_and_source_alignment_is_exact_even_with_cleaned_whitespace():
    row = fixture_paper()
    corpus = build_corpus([row], limit=1)
    raw, by_chunk = validate_source(corpus, [row])
    original = next(c for c in corpus["chunks"] if c["section_index"] == 1 and c["paragraph_index"] == 1)
    refs, ids = predictions_for_results([original, original], "p1", by_chunk, raw, 2)
    assert refs == ["A method has   multiple spaces."]
    assert len(ids) == 1
    assert gold_coverage(extract_questions([row], {"p1"}), raw) == {
        "gold_text_references": 2, "unmatched_gold_text_references": 0}
    modified = fixture_paper()
    modified["full_text"]["paragraphs"][0][0] = "Changed text."
    with pytest.raises(ValueError, match="differs"):
        validate_source(corpus, [modified])


def test_reject_scope_mismatch_or_unknown_chunks():
    rows = [fixture_paper("p1"), fixture_paper("p2")]
    corpus = build_corpus(rows, 2)
    raw, chunks = validate_source(corpus, rows)
    first = corpus["chunks"][0]
    with pytest.raises(ValueError, match="out-of-scope"):
        predictions_for_results([first], "p2", chunks, raw, 1)
    with pytest.raises(ValueError, match="unknown"):
        predictions_for_results([{"chunk_id": "fake", "paper_id": "p1"}], "p1", chunks, raw, 1)


def test_train_pilot_scoring_offline_and_no_answer_f1(tmp_path):
    rows = [fixture_paper("p2"), fixture_paper("p1")]
    corpus = build_corpus(rows, 2)
    save_corpus(corpus, tmp_path)
    calls = []

    def retrieve(query, *, root, mode, paper_id, top_k, rerank, loaded_bundle):
        calls.append((query, mode, paper_id, top_k))
        # Return only in-scope gold source paragraph: model stand-in for offline test.
        chunks = [c for c in loaded_bundle[0]["chunks"] if c["paper_id"] == paper_id]
        method = next(c for c in chunks if c["section_index"] == 1 and c["paragraph_index"] == 1)
        return {"results": [method]}

    report, audit = evaluate(tmp_path, rows, modes=["semantic", "hybrid"], ks=[1, 3, 5],
                             max_questions=0, retrieve=retrieve,
                             loaded_bundle=(corpus, None, None, None, True))
    assert len(calls) == 8
    assert len(audit) == 8
    assert report["pilot_papers"] == 2
    assert report["evaluated_questions_per_mode"] == 4
    assert report["split"] == "train"
    assert report["modes"]["semantic"]["scores"]["at_1"]["questions_with_text_gold"] == 2
    assert report["modes"]["semantic"]["scores"]["at_1"]["text_evidence_hit_rate"] == 1.0
    assert report["modes"]["semantic"]["scores"]["at_1"]["evidence_f1"] == 0.5
    assert "answer_f1" not in report["modes"]["semantic"]["scores"]["at_1"]
    assert all("SECRET GOLD ANSWER" not in str(item) for item in audit)
    with pytest.raises(ValueError, match="between 1 and 20"):
        evaluate(tmp_path, rows, modes=["hybrid"], ks=[21], loaded_bundle=(corpus, None, None, None, True))


def test_summarize_recall_denominator_excludes_no_text_gold():
    rows = [
        {"scores": {"5": {"has_text_gold": True, "f1": 1.0, "recall": 1.0, "hit": True}}},
        {"scores": {"5": {"has_text_gold": False, "f1": 0.0, "recall": 0.0, "hit": False}}},
    ]
    summary = summarize(rows, [5])["at_5"]
    assert summary["evidence_f1"] == 0.5
    assert summary["text_evidence_recall"] == 1.0
    assert summary["questions_with_text_gold"] == 1


def test_balanced_sample_spans_papers():
    questions = extract_questions([fixture_paper("a"), fixture_paper("b"), fixture_paper("c")],
                                  {"a", "b", "c"})
    subset = select_balanced_questions(questions, 3)
    assert [q.paper_id for q in subset] == ["a", "b", "c"]
    assert select_balanced_questions(questions, 0) == questions
