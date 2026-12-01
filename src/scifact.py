"""Validate the official SciFact claim-verification dataset.

SciFact uses zero-based sentence offsets in its abstract evidence annotations.
This module is deliberately free of ML dependencies so validation runs in CI.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATASET_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DATA_FILES = (
    "corpus.jsonl",
    "claims_train.jsonl",
    "claims_dev.jsonl",
    "claims_test.jsonl",
)
VALID_LABELS = {"SUPPORT", "CONTRADICT"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing SciFact file: {path}")
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
            yield item


def _check_id(value, context):
    if type(value) is not int or value < 0:
        raise ValueError(f"{context}: expected a non-negative integer ID")


def _check_text(value, context):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: expected nonempty text")


def validate_dataset(data_dir: Path) -> dict:
    """Check IDs, annotation references and zero-based evidence sentence offsets.

    Absence of a gold evidence annotation is *not* a verified negative example.
    The original test split is unlabeled and is never used for local verdict scoring.
    """
    data_dir = Path(data_dir)
    for filename in DATA_FILES:
        if not (data_dir / filename).is_file():
            raise FileNotFoundError(f"Missing SciFact file: {data_dir / filename}")

    corpus = {}
    total_sentences = 0
    for item in read_jsonl(data_dir / "corpus.jsonl"):
        doc_id = item.get("doc_id")
        _check_id(doc_id, "corpus.doc_id")
        if doc_id in corpus:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        _check_text(item.get("title"), f"document {doc_id} title")
        abstract = item.get("abstract")
        if not isinstance(abstract, list) or not all(isinstance(s, str) for s in abstract):
            raise ValueError(f"document {doc_id}: abstract must be a list of strings")
        if type(item.get("structured")) is not bool:
            raise ValueError(f"document {doc_id}: structured must be a boolean")
        corpus[doc_id] = abstract
        total_sentences += len(abstract)
    if not corpus:
        raise ValueError("The SciFact corpus is empty")

    splits = {}
    for split in ("train", "dev", "test"):
        ids = set()
        claims_with_evidence = 0
        evidence_documents = 0
        rationales = 0
        for item in read_jsonl(data_dir / f"claims_{split}.jsonl"):
            claim_id = item.get("id")
            _check_id(claim_id, f"{split} claim ID")
            if claim_id in ids:
                raise ValueError(f"Duplicate {split} claim ID: {claim_id}")
            ids.add(claim_id)
            _check_text(item.get("claim"), f"{split} claim {claim_id}")
            cited = item.get("cited_doc_ids", [])
            if not isinstance(cited, list) or any(type(d) is not int for d in cited):
                raise ValueError(f"{split} claim {claim_id}: invalid cited_doc_ids")
            evidence = item.get("evidence") or {}
            if not isinstance(evidence, dict):
                raise ValueError(f"{split} claim {claim_id}: evidence must be an object")
            if split == "test" and evidence:
                raise ValueError("Official SciFact test claims should not contain gold labels")
            if evidence:
                claims_with_evidence += 1
            for doc_key, rationale_list in evidence.items():
                try:
                    doc_id = int(doc_key)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{split} claim {claim_id}: invalid evidence document ID") from exc
                if doc_id not in corpus:
                    raise ValueError(f"{split} claim {claim_id}: unknown evidence document {doc_id}")
                if not isinstance(rationale_list, list) or not rationale_list:
                    raise ValueError(f"{split} claim {claim_id}: empty rationales for {doc_id}")
                evidence_documents += 1
                for rationale in rationale_list:
                    if not isinstance(rationale, dict) or rationale.get("label") not in VALID_LABELS:
                        raise ValueError(f"{split} claim {claim_id}: invalid evidence label")
                    positions = rationale.get("sentences")
                    if not isinstance(positions, list) or not positions:
                        raise ValueError(f"{split} claim {claim_id}: missing evidence sentences")
                    if any(type(p) is not int or p < 0 or p >= len(corpus[doc_id]) for p in positions):
                        raise ValueError(f"{split} claim {claim_id}: out-of-range evidence sentence")
                    rationales += 1
        if not ids:
            raise ValueError(f"SciFact {split} split is empty")
        splits[split] = {
            "claims": len(ids),
            "claims_with_evidence": claims_with_evidence,
            "evidence_documents": evidence_documents,
            "rationales": rationales,
        }

    return {
        "source": DATASET_URL,
        "corpus": {"documents": len(corpus), "sentences": total_sentences},
        "splits": splits,
        "sha256": {filename: file_hash(data_dir / filename) for filename in DATA_FILES},
        "notes": "Evidence-free claims are not automatically negative labels; test verdict labels are unavailable.",
    }
