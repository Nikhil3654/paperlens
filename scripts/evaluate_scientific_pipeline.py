"""Compare frozen scientific models on the same internal validation papers."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from src.scientific_ranking_training import load_training_data, evaluate_candidates
from src.scientific_embedding_training import validation_papers
from src.scientific_ranking_data import EMBEDDING_MODEL, EMBEDDING_REVISION, RERANKER_MODEL, RERANKER_REVISION
from src.qasper_pilot import load_hf_rows
from scripts.prepare_scientific_ranking import make_ranker
from scripts.train_scientific_reranker import make_predictor


def checked_checkpoint(run, manifest, kind):
    report = json.loads((run / 'summary.json').read_text())
    if (not report.get('complete') or report.get('smoke_run') or
            report.get('data_sha256') != manifest['sha256'] or
            report.get('dataset_revision') != manifest['revision'] or
            report.get('selection') != 'fine_tuned' or report.get('validation_questions') != 253):
        raise ValueError(f'Incomplete, smoke, or incompatible {kind} run: {run}')
    expected = EMBEDDING_MODEL if kind == 'embedding' else 'cross-encoder/ms-marco-MiniLM-L12-v2'
    objective = 'cosine_triplet_margin' if kind == 'embedding' else 'bce'
    if report.get('initial_model') != expected or report.get('objective') != objective:
        raise ValueError(f'Unexpected {kind} model or objective')
    if kind == 'embedding' and report.get('initial_revision') != EMBEDDING_REVISION:
        raise ValueError('Unexpected embedding model revision')
    name = f"checkpoint_epoch_{report['best_epoch']}"
    if report.get('selected_checkpoint') != name or report['best_epoch'] < 1:
        raise ValueError('Invalid selected checkpoint')
    checkpoint = run / name
    if not (checkpoint / 'model.safetensors').is_file():
        raise FileNotFoundError(checkpoint / 'model.safetensors')
    return checkpoint, report


def retrieve_pools(papers, rank, depth):
    rows = []
    for pid, chunks, questions in papers:
        by_id = {c['chunk_id']: c for c in chunks}
        inputs = [{k: v for k, v in c.items() if k != 'original_paragraph'} for c in chunks]
        rankings = rank([q['question'] for q in questions], inputs)
        if len(rankings) != len(questions):
            raise ValueError('Missing rankings')
        for q, ranked in zip(questions, rankings):
            ids = [c['chunk_id'] for c in ranked]
            if len(ids) != len(by_id) or set(ids) != set(by_id):
                raise ValueError('Ranking must contain every source chunk exactly once')
            if any(c['paper_id'] != pid or not math.isfinite(float(c['search_score'])) for c in ranked):
                raise ValueError('Invalid retrieval scores or scope')
            rows.append({**q, 'candidates': [by_id[i] for i in ids[:depth]]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('data', 'embedder-run', 'reranker-run', 'output'):
        p.add_argument('--' + flag, required=True, type=Path)
    p.add_argument('--depth', type=int, choices=[20, 40], default=20)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = p.parse_args()
    if args.output.exists():
        p.error('Output exists; choose a new directory')
    manifest, _, val = load_training_data(args.data)
    if manifest['smoke_run'] or len(val) != 253:
        p.error('Full internal validation dataset required')
    embed_path, embed_report = checked_checkpoint(args.embedder_run, manifest, 'embedding')
    rerank_path, rerank_report = checked_checkpoint(args.reranker_run, manifest, 'reranker')
    import torch
    import sentence_transformers
    import transformers
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    papers = validation_papers(load_hf_rows(manifest['revision']), manifest, val)
    args.output.mkdir(parents=True)
    ks = tuple(sorted({1, 3, 5, 10, 20, args.depth}))
    pools = {}
    report = dict(complete=False, dataset_revision=manifest['revision'], data_sha256=manifest['sha256'],
                  candidate_depth=args.depth, validation_questions=len(val), validation_papers=len(papers),
                  scope='paper-scoped internal train-split validation; not held-out or Answer F1',
                  device=args.device, torch=torch.__version__, transformers=transformers.__version__,
                  sentence_transformers=sentence_transformers.__version__,
                  pretrained_retriever=dict(model=EMBEDDING_MODEL, revision=EMBEDDING_REVISION),
                  pretrained_reranker=dict(model=RERANKER_MODEL, revision=RERANKER_REVISION),
                  trained_retriever=dict(model=embed_report['initial_model'], revision=embed_report['initial_revision'], epoch=embed_report['best_epoch'], weights_sha256=hashlib.sha256((embed_path/'model.safetensors').read_bytes()).hexdigest()),
                  trained_reranker=dict(model=rerank_report['initial_model'], revision=rerank_report['initial_revision'], epoch=rerank_report['best_epoch'], weights_sha256=hashlib.sha256((rerank_path/'model.safetensors').read_bytes()).hexdigest()),
                  retrieval={}, configurations={})
    def save():
        (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    save()
    for name, model_id, kwargs in [('pretrained', EMBEDDING_MODEL, {'revision': EMBEDDING_REVISION}), ('trained', str(embed_path), {'local_files_only': True})]:
        model = SentenceTransformer(model_id, device=args.device, trust_remote_code=False, **kwargs)
        model.max_seq_length = 512
        start = time.perf_counter()
        pools[name] = retrieve_pools(papers, make_ranker(model), args.depth)
        elapsed = time.perf_counter()-start
        # Identity ranking measures the candidate pool without invoking a reranker.
        scores, _ = evaluate_candidates(pools[name], lambda pairs: list(range(len(pairs), 0, -1)), ks=ks)
        report['retrieval'][name] = dict(scores=scores, seconds=elapsed)
        save()
        del model
        if args.device == 'cuda': torch.cuda.empty_cache()
    for name, model_id, kwargs in [('pretrained', RERANKER_MODEL, {'revision': RERANKER_REVISION}), ('trained', str(rerank_path), {'local_files_only': True})]:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, trust_remote_code=False, **kwargs).to(args.device)
        if model.config.num_labels != 1: raise ValueError('Expected one relevance logit')
        predict = make_predictor(model, tokenizer, args.device, 8, 512)
        for retriever, pool in pools.items():
            start = time.perf_counter()
            scores, rows = evaluate_candidates(pool, predict, ks=ks)
            key = f'{retriever}_retriever_{name}_reranker'
            if scores[f'at_{args.depth}']['text_evidence_recall'] != report['retrieval'][retriever]['scores'][f'at_{args.depth}']['text_evidence_recall']:
                raise ValueError('Reranking changed candidate coverage')
            report['configurations'][key] = dict(scores=scores, rerank_seconds=time.perf_counter()-start)
            (args.output/f'{key}.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
            save()
            print(key, json.dumps(scores), flush=True)
        del predict, model, tokenizer
        if args.device == 'cuda': torch.cuda.empty_cache()
    report['complete'] = True
    save()


if __name__ == '__main__':
    main()
