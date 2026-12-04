"""QASPER train-pilot evidence retrieval diagnostics.

Never use question or answer annotations to build embeddings or select passages.
Gold data is used only after retrieval to score predicted original paragraphs.

This reproduces QASPER's *text-only paragraph Evidence F1 formula* (maximum
across annotators) for a limited training pilot. It is not Answer F1 or a
held-out official evaluation. See docs/qasper_evidence_evaluation.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Callable, Mapping, Sequence

from src.qasper_pilot import _normalise_text, _sections


@dataclass(frozen=True)
class GoldQuestion:
    question_id: str
    paper_id: str
    question: str
    # One separate evidence list per annotator. Raw document text is retained.
    evidence: tuple[tuple[str, ...], ...]


def _annotation_evidence(value: object) -> list[tuple[str, ...]]:
    """Parse HF nested annotation records or original QASPER records.

    A list of evidence strings is ONE annotation; a list of answer records
    contains MULTIPLE annotations. Never merge the separate annotators.
    """
    if isinstance(value, list):
        groups: list[tuple[str, ...]] = []
        for entry in value:
            groups.extend(_annotation_evidence(entry))
        return groups
    if not isinstance(value, Mapping):
        raise ValueError("Malformed QASPER answer annotation")
    if "answer" in value:
        return _annotation_evidence(value["answer"])
    if "evidence" not in value:
        raise ValueError("QASPER answer annotation is missing evidence")
    evidence = value["evidence"]
    if not isinstance(evidence, list):
        raise ValueError("QASPER evidence must be an array")
    if all(isinstance(item, str) for item in evidence):
        return [tuple(evidence)]
    if all(isinstance(item, list) for item in evidence):
        if not all(all(isinstance(text, str) for text in group) for group in evidence):
            raise ValueError("Malformed nested QASPER evidence")
        return [tuple(group) for group in evidence]
    raise ValueError("Malformed QASPER evidence")


def _qas_items(qas: object) -> list[Mapping]:
    if isinstance(qas, list):
        if not all(isinstance(x, Mapping) for x in qas):
            raise ValueError("QASPER qas must contain question records")
        return qas
    if isinstance(qas, Mapping):
        ids, questions, answers = (qas.get(key) for key in ("question_id", "question", "answers"))
        if (not isinstance(ids, list) or not isinstance(questions, list)
                or not isinstance(answers, list)
                or len(ids) != len(questions) or len(ids) != len(answers)):
            raise ValueError("QASPER qas fields are missing or misaligned")
        return [dict(question_id=ids[i], question=questions[i], answers=answers[i])
                for i in range(len(ids))]
    raise ValueError("Missing QASPER qas annotations")


def extract_questions(source_rows: Sequence[Mapping], paper_ids: set[str]) -> list[GoldQuestion]:
    """Extract all pilot-paper questions; no gold labels enter the index."""
    questions: list[GoldQuestion] = []
    seen: set[str] = set()
    for row in sorted(source_rows, key=lambda p: str(p.get("id", ""))):
        paper_id = str(row.get("id", ""))
        if paper_id not in paper_ids:
            continue
        for qa in _qas_items(row.get("qas")):
            qid = str(qa.get("question_id", "")).strip()
            text = str(qa.get("question", "")).strip()
            if not qid or not text or qid in seen:
                raise ValueError("Missing or duplicate QASPER question ID/text")
            seen.add(qid)
            groups = _annotation_evidence(qa.get("answers"))
            if not groups:
                raise ValueError(f"QASPER question {qid} is missing answer annotations")
            groups = [tuple(s for s in group if "FLOAT SELECTED" not in s)
                      for group in groups]
            questions.append(GoldQuestion(qid, paper_id, text, tuple(groups)))
    if not questions:
        raise ValueError("No QASPER questions found for indexed pilot papers")
    return sorted(questions, key=lambda item: (item.paper_id, item.question_id))


def raw_paragraphs(row: Mapping) -> dict[tuple[int, int], str]:
    """Map indexing section/paragraph positions to ORIGINAL full paragraph text."""
    result: dict[tuple[int, int], str] = {}
    sections = [("Abstract", [row.get("abstract", "")]), *_sections(row.get("full_text"))]
    for section_index, (_name, paragraphs) in enumerate(sections):
        if not isinstance(paragraphs, list):
            raise ValueError("Malformed QASPER section paragraphs")
        for paragraph_index, text in enumerate(paragraphs, start=1):
            if isinstance(text, str) and _normalise_text(text):
                result[(section_index, paragraph_index)] = text
    return result


def validate_source(corpus: Mapping, source_rows: Sequence[Mapping]) -> tuple[dict, dict]:
    """Ensure source and indexed texts match before gold scoring.

    The raw source text is used to output exact evidence strings, never to
    change retrieval ranking. A source from a different revision must fail.
    """
    by_id = {str(row["id"]): row for row in source_rows if isinstance(row, Mapping) and "id" in row}
    wanted = {p["paper_id"] for p in corpus["papers"]}
    if wanted - by_id.keys():
        raise ValueError("QASPER source lacks some indexed pilot papers")
    raw = {pid: raw_paragraphs(by_id[pid]) for pid in wanted}
    for paragraph in corpus["paragraphs"]:
        key = (paragraph["section_index"], paragraph["paragraph_index"])
        original = raw[paragraph["paper_id"]].get(key)
        if original is None or _normalise_text(original) != paragraph["text"]:
            raise ValueError("QASPER source differs from the indexed pilot corpus")
    chunk_by_id = {chunk["chunk_id"]: chunk for chunk in corpus["chunks"]}
    if len(chunk_by_id) != len(corpus["chunks"]):
        raise ValueError("Duplicate indexed QASPER chunk IDs")
    return raw, chunk_by_id


def predictions_for_results(results: Sequence[Mapping], paper_id: str,
                            by_chunk: Mapping, raw: Mapping, k: int) -> tuple[list[str], list[str]]:
    """Dedupe retrieved chunks by paragraph, retaining exact source strings."""
    evidence, paragraph_ids = [], []
    visited: set[str] = set()
    for result in results[:k]:
        chunk_id = result.get("chunk_id")
        chunk = by_chunk.get(chunk_id)
        if chunk is None or chunk["paper_id"] != paper_id or result.get("paper_id") != paper_id:
            raise ValueError("Retrieval produced an unknown or out-of-scope QASPER chunk")
        paragraph_id = chunk["paragraph_id"]
        if paragraph_id in visited:
            continue
        visited.add(paragraph_id)
        key = (chunk["section_index"], chunk["paragraph_index"])
        evidence.append(raw[paper_id][key])
        paragraph_ids.append(paragraph_id)
    return evidence, paragraph_ids


def paragraph_f1(prediction: Sequence[str], gold: Sequence[str]) -> float:
    """Official QASPER paragraph_f1_score formula, including empty-empty."""
    if not gold and not prediction:
        return 1.0
    common = len(set(gold).intersection(prediction))
    if common == 0:
        return 0.0
    precision = common / len(prediction)
    recall = common / len(gold)
    return (2 * precision * recall) / (precision + recall)


def score_evidence(prediction: list[str], references: Sequence[Sequence[str]]) -> dict[str, float | bool]:
    """Max-over-annotators evidence F1 and descriptive recall/hit metrics."""
    f1 = max(paragraph_f1(prediction, gold) for gold in references)
    nonempty = [gold for gold in references if gold]
    if not nonempty:
        return {"f1": f1, "recall": 0.0, "hit": False, "has_text_gold": False}
    recall = max(len(set(prediction).intersection(gold)) / len(gold) for gold in nonempty)
    return {"f1": f1, "recall": recall, "hit": recall > 0, "has_text_gold": True}


def summarize(rows: Sequence[Mapping], ks: Sequence[int]) -> dict:
    """Aggregate micro-independent, question-macro descriptive scores."""
    summary = {}
    for k in ks:
        eligible = [row for row in rows if row["scores"][str(k)]["has_text_gold"]]
        summary[f"at_{k}"] = {
            "evidence_f1": round(mean(row["scores"][str(k)]["f1"] for row in rows), 6),
            "text_evidence_recall": round(mean(row["scores"][str(k)]["recall"] for row in eligible), 6) if eligible else None,
            "text_evidence_hit_rate": round(mean(float(row["scores"][str(k)]["hit"]) for row in eligible), 6) if eligible else None,
            "questions_with_text_gold": len(eligible),
            "questions_scored": len(rows),
        }
    return summary


def gold_coverage(questions: Sequence[GoldQuestion], raw: Mapping) -> dict:
    """Report gold text absent from source (e.g. noisy annotation mappings)."""
    total, unmatched = 0, 0
    for q in questions:
        valid_texts = set(raw[q.paper_id].values())
        for group in q.evidence:
            for text in group:
                total += 1
                if text not in valid_texts:
                    unmatched += 1
    return {"gold_text_references": total, "unmatched_gold_text_references": unmatched}
