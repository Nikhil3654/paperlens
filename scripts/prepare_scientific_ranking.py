"""Mine QASPER supervision using the pinned BGE-small control (Kaggle/CPU)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from src.qasper_pilot import DEFAULT_REVISION, load_hf_rows
from src.scientific_ranking_data import (
    EMBEDDING_MODEL, EMBEDDING_REVISION, RERANKER_MODEL, RERANKER_REVISION,
    PILOT_HASH, process_paper, split_papers, validate_pinned_pilot,
)


def make_ranker(embedder):
    import faiss
    import numpy as np

    def rank(questions, chunks):
        def encode(texts):
            vectors = np.asarray(embedder.encode(texts, batch_size=32,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False), dtype=np.float32)
            if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
                raise ValueError('Invalid embeddings')
            return vectors
        vectors = encode([c['text'] for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        # Full same-paper ranking for mining; top 20 matches control retrieval.
        scores, indices = index.search(encode(questions), len(chunks))
        return [[{**chunks[int(i)], 'search_score': float(score)}
                 for i, score in zip(row_indices, row_scores)]
                for row_indices, row_scores in zip(indices, scores)]
    return rank


def write_dataset(rows, rank, output, *, seed=42, max_train_papers=0, max_validation_papers=0):
    validate_pinned_pilot(rows)
    splits = split_papers(rows, seed=seed)
    selected = {key: ids[:limit] if limit else ids for key, ids, limit in
                [('train', splits['train'], max_train_papers), ('validation', splits['validation'], max_validation_papers)]}
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}. Choose a new directory.')
    output.parent.mkdir(parents=True, exist_ok=True)
    by_id = {str(row['id']): row for row in rows}
    stats, checksums = {}, {}
    with tempfile.TemporaryDirectory(prefix='.ranking-', dir=output.parent) as temp:
        folder = Path(temp) / 'dataset'
        folder.mkdir()
        for split in ('train', 'validation'):
            totals = Counter()
            path = folder / f'{split}.jsonl'
            with path.open('w', encoding='utf-8', newline='\n') as handle:
                for i, pid in enumerate(selected[split], 1):
                    examples, counts = process_paper(by_id[pid], split, rank, seed=seed)
                    totals.update(counts)
                    for example in examples:
                        handle.write(json.dumps(example, ensure_ascii=False, allow_nan=False) + '\n')
                    if i % 25 == 0 or i == len(selected[split]):
                        print(f'{split}: {i}/{len(selected[split])} papers', flush=True)
            if not path.stat().st_size:
                raise ValueError(f'Empty {split} output')
            stats[split] = dict(totals)
            checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {'dataset': 'allenai/qasper', 'source_split': 'train', 'revision': DEFAULT_REVISION,
                    'pilot_hash': PILOT_HASH, 'seed': seed, 'splits': splits, 'selected': selected,
                    'smoke_run': bool(max_train_papers or max_validation_papers), 'candidate_depth': 20,
                    'embedding_model': EMBEDDING_MODEL, 'embedding_revision': EMBEDDING_REVISION,
                    'initial_reranker': RERANKER_MODEL, 'initial_reranker_revision': RERANKER_REVISION,
                    'statistics': stats, 'sha256': checksums,
                    'note': 'Weak chunk labels; unannotated negatives may be relevant. Validation is internal, not official held-out.'}
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        os.rename(folder, output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--output', type=Path, default=Path('data/qasper/scientific_ranking'))
    parser.add_argument('--max-train-papers', type=int, default=0)
    parser.add_argument('--max-validation-papers', type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.max_train_papers, args.max_validation_papers) < 0:
        parser.error('Paper limits must be nonnegative')
    if args.output.exists():
        parser.error('Output already exists; use a new directory')
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('Enable a GPU accelerator or use --device cpu')
    from sentence_transformers import SentenceTransformer
    rows = load_hf_rows(DEFAULT_REVISION)
    validate_pinned_pilot(rows)
    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device=args.device)
    manifest = write_dataset(rows, make_ranker(model), args.output,
                             max_train_papers=args.max_train_papers,
                             max_validation_papers=args.max_validation_papers)
    print(json.dumps({'statistics': manifest['statistics'], 'sha256': manifest['sha256'],
                      'smoke_run': manifest['smoke_run']}, indent=2))
    print(f'Saved dataset: {args.output}')


if __name__ == '__main__':
    main()
