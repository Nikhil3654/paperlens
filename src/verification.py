"""Evidence-level scientific claim verification for the original SciFact release.

Oracle evidence is used only for the oracle experiment. Automatic evidence
selection never reads gold sentence offsets; missing annotations are not
interpreted as neutral examples.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_LABELS = ("entailment", "neutral", "contradiction")
GOLD_LABELS = ("SUPPORT", "CONTRADICT")
VERDICT_MAP = {
    "entailment": "SUPPORT",
    "neutral": "INSUFFICIENT",
    "contradiction": "CONTRADICT",
}


def gold_cases(corpus: Iterable[dict], claims: Iterable[dict]) -> list[dict]:
    """Create one supervised example per annotated claim-document pair.

    For documents with multiple gold rationales, choose the shortest complete
    rationale deterministically for the oracle input. All rationales remain
    available for evaluating automatically selected evidence.
    """
    documents = {int(doc["doc_id"]): doc for doc in corpus}
    cases = []
    for claim in claims:
        for key, rationales in sorted((claim.get("evidence") or {}).items(), key=lambda pair: int(pair[0])):
            if not rationales:
                continue
            doc_id = int(key)
            if doc_id not in documents:
                raise ValueError(f"Missing document {doc_id} for claim {claim['id']}")
            labels = {r["label"] for r in rationales}
            if labels - set(GOLD_LABELS) or len(labels) != 1:
                raise ValueError(f"Conflicting/invalid evidence labels for claim {claim['id']} doc {doc_id}")
            abstract = documents[doc_id]["abstract"]
            sets = []
            for rationale in rationales:
                ids = tuple(sorted(set(rationale["sentences"])))
                if not ids or any(type(i) is not int or i < 0 or i >= len(abstract) for i in ids):
                    raise ValueError(f"Invalid sentence references for claim {claim['id']} doc {doc_id}")
                sets.append(ids)
            oracle_ids = min(sets, key=lambda item: (len(item), item))
            cases.append({
                "claim_id": int(claim["id"]),
                "claim": claim["claim"],
                "doc_id": doc_id,
                "title": documents[doc_id]["title"],
                "abstract": abstract,
                "gold_label": next(iter(labels)),
                "gold_sets": sets,
                "oracle_ids": oracle_ids,
            })
    if not cases:
        raise ValueError("No annotated claim-document pairs to verify")
    return cases


def select_sentence_ids(claim: str, abstract: list[str], top_n: int = 2) -> tuple[int, ...]:
    """Lexical, label-free evidence selection within a candidate abstract."""
    if top_n < 1:
        raise ValueError("top_n must be positive")
    if not abstract:
        return ()
    terms = set(re.findall(r"[a-z0-9]+", claim.lower()))
    scores = [len(terms & set(re.findall(r"[a-z0-9]+", sentence.lower()))) for sentence in abstract]
    best = sorted(range(len(abstract)), key=lambda i: (-scores[i], i))[:top_n]
    return tuple(sorted(best))


def evidence_text(abstract: list[str], sentence_ids: Iterable[int]) -> str:
    return " ".join(abstract[i] for i in sentence_ids).strip()


def has_complete_rationale(selected_ids: Iterable[int], gold_sets: Iterable[Iterable[int]]) -> bool:
    chosen = set(selected_ids)
    return any(set(ids).issubset(chosen) for ids in gold_sets)


def make_inputs(cases: list[dict], mode: str, top_n: int = 2) -> list[dict]:
    if mode not in {"oracle", "selected"}:
        raise ValueError(f"Unknown mode: {mode}")
    tasks = []
    for case in cases:
        ids = (case["oracle_ids"] if mode == "oracle" else
               select_sentence_ids(case["claim"], case["abstract"], top_n))
        tasks.append({
            "case": case,
            "sentence_ids": ids,
            "premise": evidence_text(case["abstract"], ids),
            "has_gold_rationale": has_complete_rationale(ids, case["gold_sets"]),
        })
    return tasks


def make_retrieved_inputs(corpus: Iterable[dict], claims: Iterable[dict], rankings: dict[int, list[int]], top_n: int = 2) -> list[dict]:
    """Use rank-one retrieval WITHOUT using gold labels to select a document.

    Gold annotations are inspected only after selection for diagnostics.
    Unannotated retrieved docs cannot be scored as confirmed neutral cases.
    """
    documents = {int(doc["doc_id"]): doc for doc in corpus}
    tasks = []
    for claim in claims:
        if not claim.get("evidence"):
            continue
        claim_id = int(claim["id"])
        ids = rankings.get(claim_id)
        if not ids:
            raise ValueError(f"Missing retrieval ranking for annotated claim {claim_id}")
        doc_id = int(ids[0])
        if doc_id not in documents:
            raise ValueError(f"Unknown retrieved document ID {doc_id} for claim {claim_id}")
        doc = documents[doc_id]
        selected = select_sentence_ids(claim["claim"], doc["abstract"], top_n)
        rationales = (claim.get("evidence") or {}).get(str(doc_id), [])
        known_gold = bool(rationales)
        labels = {r["label"] for r in rationales}
        if len(labels) > 1:
            raise ValueError(f"Ambiguous gold labels for claim {claim_id} document {doc_id}")
        gold_sets = [tuple(sorted(set(r["sentences"]))) for r in rationales]
        tasks.append({
            "case": {"claim_id": claim_id, "claim": claim["claim"], "doc_id": doc_id,
                     "title": doc["title"], "gold_label": next(iter(labels)) if known_gold else None,
                     "gold_sets": gold_sets},
            "sentence_ids": selected,
            "premise": evidence_text(doc["abstract"], selected),
            "has_gold_rationale": has_complete_rationale(selected, gold_sets) if known_gold else False,
            "known_gold_document": known_gold,
        })
    if not tasks:
        raise ValueError("No annotated claims and retrieval rankings to verify")
    return tasks


def make_rows(tasks: list[dict], probabilities: list[dict[str, float]], mode: str) -> list[dict]:
    if len(tasks) != len(probabilities):
        raise ValueError("Number of predictions does not match the number of evidence inputs")
    rows = []
    for task, scores in zip(tasks, probabilities):
        if set(scores) != set(NLI_LABELS):
            raise ValueError(f"Unexpected NLI classes: {sorted(scores)}")
        winner = max(NLI_LABELS, key=lambda label: scores[label])
        case = task["case"]
        rows.append({
            "mode": mode,
            "claim_id": case["claim_id"],
            "doc_id": case["doc_id"],
            "claim": case["claim"],
            "paper_title": case["title"],
            "gold_label": case.get("gold_label"),
            "predicted_label": VERDICT_MAP[winner],
            "confidence": float(scores[winner]),
            "entailment": float(scores["entailment"]),
            "neutral": float(scores["neutral"]),
            "contradiction": float(scores["contradiction"]),
            "sentence_ids": list(task["sentence_ids"]),
            "gold_sentence_sets": [list(ids) for ids in case.get("gold_sets", [])],
            "evidence": task["premise"],
            "gold_rationale_covered": bool(task["has_gold_rationale"]),
            "known_gold_document": bool(task.get("known_gold_document", True)),
        })
    return rows


def score_rows(rows: list[dict], mode: str) -> dict:
    if not rows:
        raise ValueError("Cannot evaluate an empty set of predictions")
    known = [row for row in rows if row["gold_label"] in GOLD_LABELS]
    result = {"count": len(rows), "mode": mode, "known_gold_document_count": len(known)}
    result["neutral_prediction_rate"] = sum(row["predicted_label"] == "INSUFFICIENT" for row in rows) / len(rows)
    result["correct_with_complete_rationale_rate"] = sum(
        row["gold_label"] == row["predicted_label"] and row["gold_rationale_covered"] for row in rows
    ) / len(rows)
    result["complete_rationale_rate"] = sum(row["gold_rationale_covered"] for row in rows) / len(rows)
    if not known:
        result.update({"conditional_accuracy": None, "macro_f1_known_gold": None})
        return result
    result["conditional_accuracy"] = sum(row["gold_label"] == row["predicted_label"] for row in known) / len(known)
    per_class = {}
    for label in GOLD_LABELS:
        tp = sum(row["gold_label"] == label and row["predicted_label"] == label for row in known)
        fp = sum(row["gold_label"] != label and row["predicted_label"] == label for row in known)
        fn = sum(row["gold_label"] == label and row["predicted_label"] != label for row in known)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"gold_count": sum(row["gold_label"] == label for row in known),
                            "precision": precision, "recall": recall, "f1": f1}
    result["per_class"] = per_class
    result["macro_f1_known_gold"] = sum(per_class[label]["f1"] for label in GOLD_LABELS) / len(GOLD_LABELS)
    result["confusion"] = {
        actual: {predicted: sum(row["gold_label"] == actual and row["predicted_label"] == predicted for row in known)
                 for predicted in ("SUPPORT", "CONTRADICT", "INSUFFICIENT")}
        for actual in GOLD_LABELS
    }
    return result


class NliVerifier:
    """Lazy-load a free NLI checkpoint; labels are checked against model config."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None,
                 max_length: int = 512, revision: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {"revision": revision} if revision is not None else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
        self.model.to(self.device).eval()
        self.model_name = model_name
        self.max_length = max_length
        label_by_id = {int(i): str(label).lower() for i, label in self.model.config.id2label.items()}
        if set(label_by_id.values()) == set(NLI_LABELS):
            self.label_by_id = label_by_id
        elif model_name == MODEL_NAME and all(label_by_id.get(i) == f"label_{i}" for i in range(3)):
            # Official model card documents: entailment, neutral, contradiction.
            self.label_by_id = dict(enumerate(NLI_LABELS))
        else:
            raise ValueError(f"Unknown NLI model class ordering: {label_by_id}")

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[dict[str, float]]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        predictions = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            enc = self.tokenizer([premise for premise, _ in batch],
                                 [hypothesis for _, hypothesis in batch],
                                 return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.max_length)
            enc = {key: value.to(self.device) for key, value in enc.items()}
            with self.torch.inference_mode():
                logits = self.model(**enc).logits
                probs = self.torch.softmax(logits, dim=-1).cpu().tolist()
            for values in probs:
                predictions.append({self.label_by_id[i]: float(value) for i, value in enumerate(values)})
        return predictions
