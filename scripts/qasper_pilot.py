"""Build and inspect an isolated, reproducible 50-paper QASPER pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.qasper_pilot import (
    DEFAULT_REVISION, DEFAULT_ROOT, build_corpus, load_corpus,
    load_hf_rows, read_local_rows, save_corpus,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="Prepare 50 QASPER training papers (no gold labels)")
    imp.add_argument("--limit", type=int, default=50)
    imp.add_argument("--revision", default=DEFAULT_REVISION)
    imp.add_argument("--source", type=Path, help="Read a local .json/.jsonl instead of Hugging Face")
    idx = sub.add_parser("build", help="Build/reuse a persistent BGE + FAISS pilot index")
    qry = sub.add_parser("search", help="Retrieve cited QASPER sections and paragraphs")
    qry.add_argument("--query", required=True)
    qry.add_argument("--mode", choices=["semantic", "hybrid"], default="hybrid")
    qry.add_argument("--top-k", type=int, default=5)
    qry.add_argument("--paper-id", help="Optional exact QASPER paper ID")
    qry.add_argument("--rerank", action="store_true", help="Apply MiniLM reranking")
    sub.add_parser("status", help="Show pilot corpus and first few paper IDs")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Local pilot directory")
    args = parser.parse_args(argv)
    root = args.root

    if args.command == "import":
        rows = read_local_rows(args.source) if args.source else load_hf_rows(args.revision)
        corpus = build_corpus(rows, args.limit, revision=args.revision if not args.source else f"local:{args.source.name}")
        print(json.dumps(save_corpus(corpus, root), indent=2))
    elif args.command == "status":
        corpus, manifest = load_corpus(root)
        print(json.dumps({**manifest, "sample_papers": corpus["papers"][:5]}, indent=2))
    elif args.command == "build":
        from src.qasper_search import load_or_build_index
        corpus, index, _vectors, _model, hit = load_or_build_index(root)
        print(json.dumps({"papers": len(corpus["papers"]), "chunks": index.ntotal,
                          "index_cache_hit": hit}, indent=2))
    elif args.command == "search":
        from src.qasper_search import query_pilot
        print(json.dumps(query_pilot(args.query, root, mode=args.mode, top_k=args.top_k,
                                     paper_id=args.paper_id, rerank=args.rerank), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
