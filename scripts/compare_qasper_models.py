"""Compare QASPER model configurations without changing the production index.
Train-pilot diagnostics only. The existing exact-text evidence scorer is reused.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.evaluate_qasper import evaluate
from src.qasper_pilot import DEFAULT_ROOT, load_corpus, load_hf_rows, read_local_rows

SMALL = 'BAAI/bge-small-en-v1.5'
BASE = 'BAAI/bge-base-en-v1.5'
MINILM = 'cross-encoder/ms-marco-MiniLM-L6-v2'
BGE_RERANKER = 'BAAI/bge-reranker-base'
INSTRUCTION = 'Represent this sentence for searching relevant passages: '
PILOT_HASH = '05205eed60a04a8b26ab2fbf62df2325e15e1e58552fd819f01b85439ec279bc'


@dataclass(frozen=True)
class Configuration:
    embedding: str
    reranker: str
    query_prefix: str = ''


CONFIGS = {
    'control': Configuration(SMALL, MINILM),
    'query_instruction': Configuration(SMALL, MINILM, INSTRUCTION),
    'strong_reranker': Configuration(SMALL, BGE_RERANKER, INSTRUCTION),
    'strong_retriever': Configuration(BASE, BGE_RERANKER, INSTRUCTION),
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def validate_revisions(revisions, names):
    for name in names:
        value = revisions.get(name)
        if not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{40}', value):
            raise ValueError(f'Missing immutable model revision for {name}')
    return {name: revisions[name] for name in sorted(names)}


def resolve_revisions(configs, source=None):
    names = {name for cfg in configs for name in (cfg.embedding, cfg.reranker)}
    if source is not None:
        return validate_revisions(json.loads(source.read_text(encoding='utf-8')), names)
    from huggingface_hub import HfApi
    api = HfApi()
    return validate_revisions({name: api.model_info(name).sha for name in sorted(names)}, names)


class ExperimentRetriever:
    """Private in-memory paper-scoped indexes; never overwrite production caches."""
    def __init__(self, corpus, config, embedder, reranker, build_index, search, rerank):
        self.config, self.embedder, self.reranker = config, embedder, reranker
        self.search, self.rerank = search, rerank
        chunks = corpus['chunks']
        # Encode ONLY document text; never reference answers or gold evidence.
        vectors = np.asarray(embedder.encode([c['text'] for c in chunks], batch_size=32,
                            show_progress_bar=True, convert_to_numpy=True,
                            normalize_embeddings=True), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(chunks) or not np.isfinite(vectors).all():
            raise ValueError('Invalid experiment document embeddings')
        positions = {}
        for i, c in enumerate(chunks):
            positions.setdefault(c['paper_id'], []).append(i)
        self.scopes = {pid: ([chunks[i] for i in ids], build_index(vectors[ids]))
                       for pid, ids in positions.items()}

    def __call__(self, question, *, root, mode, paper_id, top_k, rerank, loaded_bundle):
        if mode != 'semantic' or not rerank or not 1 <= top_k <= 20:
            raise ValueError('Experiment requires semantic reranking with depth <= 20')
        chunks, index = self.scopes[paper_id]
        # Same 20-candidate budget for all variants, even if scoring only at k=3.
        candidates = self.search(self.config.query_prefix + question, chunks,
                                 self.embedder, index, top_k=20)
        # Original question is used for cross-encoding, NOT the embedding instruction.
        ranked = self.rerank(question, candidates, self.reranker, top_k=top_k)
        return {'results': ranked}


def run_one(root, corpus, source_rows, config, revisions, *, device, max_questions):
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from src.search_index import build_search_index, search_chunks
    from src.reranker import rerank_chunks
    start = perf_counter()
    embedder = SentenceTransformer(config.embedding, revision=revisions[config.embedding], device=device)
    reranker = CrossEncoder(config.reranker, revision=revisions[config.reranker], device=device)
    retrieve = ExperimentRetriever(corpus, config, embedder, reranker,
                                   build_search_index, search_chunks, rerank_chunks)
    prep_seconds = perf_counter() - start
    report, rows = evaluate(root, source_rows, modes=['semantic'], ks=[1, 3, 5, 10, 20],
                            max_questions=max_questions, rerank=True, retrieve=retrieve,
                            loaded_bundle=(corpus, None, None, None, True))
    report.update(configuration=asdict(config), model_revisions={m: revisions[m] for m in
                  (config.embedding, config.reranker)}, device=device,
                  candidate_depth=20, preparation_seconds=round(prep_seconds, 3),
                  environment={name: version(name) for name in
                               ('torch', 'sentence-transformers', 'transformers', 'numpy')},
                  latency_note='Per-question retrieval/reranking with scoped indexes and models already loaded; not directly comparable to prior Windows timings.')
    return report, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path, default=Path('reports/qasper_model_comparison'))
    parser.add_argument('--configs', nargs='+', choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--max-questions', type=int, default=0)
    parser.add_argument('--revisions', type=Path, help='Reuse revisions.json from a previous run')
    args = parser.parse_args(argv)
    if args.max_questions < 0:
        parser.error('--max-questions must be nonnegative')
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA not available. Enable a Kaggle GPU or use --device cpu.')
    corpus, manifest = load_corpus(args.root)
    if manifest['corpus_sha256'] != PILOT_HASH:
        parser.error('Corpus differs from the original 50-paper pilot. Recreate it before comparing.')
    rows = read_local_rows(args.source) if args.source else load_hf_rows(manifest['revision'])
    names = list(dict.fromkeys(args.configs))
    revisions = resolve_revisions([CONFIGS[name] for name in names], args.revisions)
    write_json(args.output / 'revisions.json', revisions)
    summary = {'split': 'train', 'corpus_sha256': manifest['corpus_sha256'],
               'device': args.device, 'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
               'configurations': {}, 'note': 'Training diagnostics only; no Answer F1 or held-out score.'}
    for name in names:
        print(f'\nRunning {name}', flush=True)
        report, predictions = run_one(args.root, corpus, rows, CONFIGS[name], revisions,
                                      device=args.device, max_questions=args.max_questions)
        folder = args.output / name
        write_json(folder / 'metrics.json', report)
        (folder / 'per_question.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                                          for row in predictions), encoding='utf-8')
        scores = report['modes']['semantic']['scores']
        summary['configurations'][name] = {'questions': report['evaluated_questions_per_mode'],
            'f1_at_1': scores['at_1']['evidence_f1'], 'f1_at_3': scores['at_3']['evidence_f1'],
            'recall_at_5': scores['at_5']['text_evidence_recall'],
            'recall_at_20': scores['at_20']['text_evidence_recall'],
            'hit_at_20': scores['at_20']['text_evidence_hit_rate'],
            'latency_s': report['modes']['semantic']['latency_s']}
        write_json(args.output / 'summary.json', summary)
        print(json.dumps(summary['configurations'][name], indent=2), flush=True)
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    print(f'\nSaved comparison: {args.output / "summary.json"}')


if __name__ == '__main__':
    main()
