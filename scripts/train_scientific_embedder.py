"""Fine-tune pinned BGE-small using explicit triplets and full-paper retrieval."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

from src.scientific_ranking_training import load_training_data
from src.scientific_ranking_data import EMBEDDING_MODEL, EMBEDDING_REVISION
from src.qasper_pilot import load_hf_rows
from src.scientific_embedding_training import build_triplets, validation_papers, evaluate_retrieval, cosine_triplet_loss
from scripts.prepare_scientific_ranking import make_ranker


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def prepare_features(model, texts, device):
    """Prepare training inputs across Sentence Transformers versions.

    Newer versions return metadata alongside tensors; metadata must not be
    moved to a device. Prefer preprocess(), retaining tokenize() for older models.
    """
    import torch

    preprocess = getattr(model, 'preprocess', None)
    features = preprocess(texts) if callable(preprocess) else model.tokenize(texts)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in features.items()}


def train_epoch(model, loader, optimizer, scheduler, scaler, device, amp, margin):
    import torch
    model.train()
    total = count = 0
    for batch in loader:
        q, p, n = [list(batch[k]) for k in ('question', 'positive', 'negative')]
        features = prepare_features(model, q+p+n, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            embeddings = model(features)['sentence_embedding']
            loss = cosine_triplet_loss(*embeddings.split(len(q)), margin=margin)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite triplet loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            scheduler.step()
        total += loss.item()*len(q)
        count += len(q)
    return total/count


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/qasper/scientific_ranking'))
    p.add_argument('--output', type=Path, default=Path('reports/scientific_embedder'))
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--patience', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=8, help='Triplets per batch; three sequences each')
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--margin', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fp32', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Limit to 128 triplets and two validation papers; not comparable')
    args = p.parse_args(argv)
    if min(args.epochs,args.batch_size,args.patience) < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not 0 < args.margin < 2:
        p.error('Invalid training configuration')
    if args.output.exists():
        p.error('Output exists; use a new directory')
    manifest, train, val = load_training_data(args.data)
    if manifest['smoke_run'] and not args.smoke:
        p.error('Smoke dataset requires --smoke')
    import torch
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    from transformers import get_linear_schedule_with_warmup
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('Enable GPU or use --device cpu')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    device = args.device
    amp = device == 'cuda' and not args.fp32
    examples = build_triplets(train, seed=args.seed)
    papers = validation_papers(load_hf_rows(manifest['revision']), manifest, val)
    if args.smoke:
        random.Random(args.seed).shuffle(examples)
        examples, papers = examples[:128], papers[:2]
    print(f'Triplets: {len(examples)}; validation papers: {len(papers)}; questions: {sum(len(q) for _,_,q in papers)}', flush=True)
    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device=device, trust_remote_code=False)
    # Preserve BGE's original pooling and max length, and the no-prefix control.
    model.max_seq_length = 512
    loader = torch.utils.data.DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                                         generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps = len(loader)*args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps*.1), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(dataset_revision=manifest['revision'], data_sha256=manifest['sha256'],
                  manifest_sha256=hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest(),
                  initial_model=EMBEDDING_MODEL, initial_revision=EMBEDDING_REVISION,
                  objective='cosine_triplet_margin', margin=args.margin, train_triplets=len(examples),
                  validation_papers=len(papers), validation_questions=sum(len(q) for _,_,q in papers),
                  device=device, gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
                  torch=torch.__version__, transformers=transformers.__version__,
                  sentence_transformers=sentence_transformers.__version__, fp16_training=amp,
                  seed=args.seed, epochs_requested=args.epochs, batch_size=args.batch_size,
                  learning_rate=args.learning_rate, max_length=512, patience=args.patience,
                  smoke_run=args.smoke, query_prefix='', candidate_scope='all chunks of each validation paper',
                  selection_metric='internal validation text evidence recall@20', epochs=[], complete=False,
                  note='Internal train-split validation; exact-text paragraph scoring; weak negative labels; no official held-out or Answer F1.')
    best_score, best_epoch, best_path = -1., None, None
    for epoch in range(args.epochs+1):
        start = time.perf_counter()
        loss = train_epoch(model, loader, optimizer, scheduler, scaler, device, amp, args.margin) if epoch else None
        train_seconds = time.perf_counter()-start if epoch else None
        start = time.perf_counter()
        model.eval()
        scores, questions, parity = evaluate_retrieval(papers, make_ranker(model))
        record = dict(epoch=epoch, training_loss=loss, training_seconds=train_seconds,
                      validation_seconds=time.perf_counter()-start, scores=scores)
        if epoch == 0:
            report['epoch_zero_candidate_parity'] = parity
            print('Epoch-zero frozen candidate parity:', parity, flush=True)
        write_json(args.output/f'epoch_{epoch}_questions.json', questions)
        report['epochs'].append(record)
        score = scores['at_20']['text_evidence_recall']
        if score is None:
            raise ValueError('No textual validation evidence')
        previous = best_path
        if score > best_score:
            best_score, best_epoch = score, epoch
            if epoch:
                # Publish new checkpoint before removing a superseded one.
                staging = args.output/f'.checkpoint_epoch_{epoch}.tmp'
                best_path = args.output/f'checkpoint_epoch_{epoch}'
                model.save_pretrained(str(staging), safe_serialization=True)
                if not (staging/'model.safetensors').is_file() or not (staging/'modules.json').is_file():
                    raise RuntimeError('Incomplete SentenceTransformer checkpoint')
                os.rename(staging, best_path)
        report.update(best_epoch=best_epoch, best_recall_at_20=best_score,
                      selected_checkpoint=best_path.name if best_path else None,
                      selection='fine_tuned' if best_epoch else 'pretrained_baseline')
        stop = epoch-best_epoch >= args.patience and epoch < args.epochs
        report.update(complete=epoch==args.epochs or stop, epochs_completed=epoch,
                      stop_reason='early_stopping' if stop else ('max_epochs' if epoch==args.epochs else None))
        write_json(args.output/'summary.json', report)
        if previous is not None and previous != best_path:
            shutil.rmtree(previous)
        print(json.dumps(record, indent=2), flush=True)
        if stop:
            break
    print(f'Selected epoch {best_epoch}; Recall@20 {best_score:.6f}', flush=True)


if __name__ == '__main__':
    main()
