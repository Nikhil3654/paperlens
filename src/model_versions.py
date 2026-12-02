"""Validate exact model revisions; never silently substitute a moving branch."""
from __future__ import annotations

import json
import re
from pathlib import Path

REVISION = re.compile(r"[0-9a-f]{40}\Z")


def load_model_lock(path: Path, embedding: str, verifier: str, sentence_ranker: str) -> dict[str, str]:
    """Return verified repository SHAs keyed by pipeline component."""
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = {"embedding": embedding, "verifier": verifier, "sentence_ranker": sentence_ranker}
    if not isinstance(record, dict) or set(record) != {"models"}:
        raise ValueError("Model lock must contain exactly a models object")
    models = record["models"]
    if not isinstance(models, dict) or set(models) != set(expected):
        raise ValueError("Model lock has missing or unexpected models")
    revisions = {}
    for key, name in expected.items():
        entry = models[key]
        if not isinstance(entry, dict) or set(entry) != {"name", "revision"}:
            raise ValueError(f"Invalid model lock entry for {key}")
        revision = entry["revision"]
        if entry["name"] != name or not isinstance(revision, str) or not REVISION.fullmatch(revision):
            raise ValueError(f"Invalid model name/revision for {key}")
        revisions[key] = revision
    return revisions
