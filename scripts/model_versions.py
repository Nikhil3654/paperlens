"""Resolve Hugging Face model revisions once, then commit the lock before dev evaluation.

This script needs Internet only when creating the lock. Inference accepts the
pinned revisions via scripts.claim_verifier --model-lock and works from cache.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.claim_verifier import EMBEDDING_MODEL, RERANKER_MODEL
from src.verification import MODEL_NAME


def make_lock(hub) -> dict:
    models = {"embedding": EMBEDDING_MODEL, "verifier": MODEL_NAME,
              "sentence_ranker": RERANKER_MODEL}
    return {"models": {key: {"name": name, "revision": hub.model_info(name).sha}
                       for key, name in models.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("model_revisions.json"))
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Model lock already exists; refusing to overwrite it")
    from huggingface_hub import HfApi
    from src.model_versions import load_model_lock
    record = make_lock(HfApi())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Validation also prevents accidental floating branch references.
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    load_model_lock(args.output, EMBEDDING_MODEL, MODEL_NAME, RERANKER_MODEL)
    print("Saved model lock:", args.output)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
