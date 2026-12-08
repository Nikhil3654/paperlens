"""Fine-tune a pinned single-logit reranker, retaining the best validation checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

from src.scientific_ranking_training import load_training_data, positive_weight, evaluate_candidates, build_pairwise_examples


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def train_epoch(model, tokenizer, loader, optimizer, scheduler, scaler, device, weight, max_length, amp):
    import torch
    model.train()
    total, count = 0., 0
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    for batch in loader:
        inputs = tokenizer(batch['question'], batch['text'], padding=True, truncation=True,
                           max_length=max_length, return_tensors='pt').to(device)
        labels = batch['label'].to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(**inputs).logits.reshape(-1)
            loss = loss_fn(logits.float(), labels)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


def train_pairwise_epoch(model, tokenizer, loader, optimizer, scheduler, scaler, device, max_length, amp):
    """Minimize -log sigmoid(positive logit - negative logit)."""
    import torch
    model.train()
    total, count = 0., 0
    for batch in loader:
        questions = list(batch['question'])
        n = len(questions)
        inputs = tokenizer(questions + questions, list(batch['positive']) + list(batch['negative']),
                           padding=True, truncation=True, max_length=max_length, return_tensors='pt').to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(**inputs).logits.reshape(-1).float()
            loss = torch.nn.functional.softplus(logits[n:] - logits[:n]).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite pairwise loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        total += loss.item() * n
        count += n
    return total / count


def make_predictor(model, tokenizer, device, batch_size, max_length):
    import torch
    def predict(pairs):
        model.eval()
        values = []
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                q, text = zip(*pairs[start:start+batch_size])
                inputs = tokenizer(list(q), list(text), padding=True, truncation=True,
                                   max_length=max_length, return_tensors='pt').to(device)
                # FP32 evaluation, identical for baseline and trained checkpoints.
                values.extend(model(**inputs).logits.float().reshape(-1).cpu().tolist())
        return values
    return predict


def resolve_initial_model(manifest, model_id=None, revision=None):
    if (model_id is None) != (revision is None):
        raise ValueError('Provide both --model and --revision')
    if model_id is None:
        return manifest['initial_reranker'], manifest['initial_reranker_revision']
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*', model_id) or Path(model_id).exists():
        raise ValueError('Expected a Hugging Face repository ID')
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Expected an immutable 40-character model commit SHA')
    return model_id, revision


def should_stop(epoch, best_epoch, patience):
    return patience > 0 and epoch > 0 and epoch - best_epoch >= patience


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/qasper/scientific_ranking'))
    p.add_argument('--output', type=Path, default=Path('reports/scientific_reranker'))
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--model', help='Optional Hugging Face single-logit reranker repository')
    p.add_argument('--revision', help='Required immutable commit SHA for --model')
    p.add_argument('--objective', choices=['bce', 'pairwise'], default='bce')
    p.add_argument('--patience', type=int, default=0, help='Stop after this many non-improving epochs; 0 disables')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--eval-batch-size', type=int, default=16)
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fp32', action='store_true', help='Disable mixed-precision training')
    p.add_argument('--allow-smoke', action='store_true')
    args = p.parse_args(argv)
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        p.error('Invalid training configuration')
    if args.patience < 0:
        p.error('Patience must be nonnegative')
    if args.output.exists():
        p.error('Output exists; choose a new directory')
    manifest, train, validation = load_training_data(args.data)
    if manifest['smoke_run'] and not args.allow_smoke:
        p.error('Smoke data requires --allow-smoke')
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    import transformers
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    device = args.device
    amp = device == 'cuda' and not args.fp32
    try:
        model_id, revision = resolve_initial_model(manifest, args.model, args.revision)
    except ValueError as exc:
        p.error(str(exc))
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, trust_remote_code=False).to(device)
    if model.config.num_labels != 1:
        raise ValueError('Expected a single-logit relevance head')
    max_length = 512
    generator = torch.Generator().manual_seed(args.seed)
    # Keep only the fields needed for training. No reference answers in model input.
    examples = (build_pairwise_examples(train, seed=args.seed) if args.objective == 'pairwise'
                else [{k: row[k] for k in ('question', 'text', 'label')} for row in train])
    loader = torch.utils.data.DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                                         generator=generator, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * .1), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    weight = positive_weight(train)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'dataset_revision': manifest['revision'], 'data_sha256': manifest['sha256'],
              'manifest_sha256': hashlib.sha256((args.data / 'manifest.json').read_bytes()).hexdigest(),
              'initial_model': model_id, 'initial_revision': revision, 'smoke_run': manifest['smoke_run'],
              'train_pairs': len(train), 'validation_questions': len(validation),
              'objective': args.objective, 'optimization_examples': len(examples),
              'positive_weight': weight if args.objective == 'bce' else None,
              'device': device, 'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
              'torch': torch.__version__, 'transformers': transformers.__version__, 'fp16_training': amp,
              'seed': args.seed, 'epochs_requested': args.epochs, 'batch_size': args.batch_size,
              'eval_batch_size': args.eval_batch_size, 'learning_rate': args.learning_rate,
              'max_length': max_length, 'optimizer_steps_planned': total_steps,
              'patience': args.patience, 'parameter_count': sum(p.numel() for p in model.parameters()),
              'selection_metric': 'exact-text internal validation evidence_f1@3', 'epochs': [],
              'note': 'Internal training-split evaluation only; no official held-out or Answer F1. Weak negatives may be relevant.'}
    best_score, best_epoch = -1., None
    predictor = make_predictor(model, tokenizer, device, args.eval_batch_size, max_length)
    for epoch in range(args.epochs + 1):
        start = time.perf_counter()
        if epoch == 0:
            loss = None
        elif args.objective == 'pairwise':
            loss = train_pairwise_epoch(model, tokenizer, loader, optimizer, scheduler, scaler, device, max_length, amp)
        else:
            loss = train_epoch(model, tokenizer, loader, optimizer, scheduler, scaler, device, weight, max_length, amp)
        training_seconds = time.perf_counter() - start if epoch else None
        start = time.perf_counter()
        scores, per_question = evaluate_candidates(validation, predictor)
        record = {'epoch': epoch, 'training_loss': loss, 'scores': scores,
                  'training_seconds': training_seconds, 'validation_seconds': time.perf_counter() - start}
        report['epochs'].append(record)
        write_json(args.output / f'epoch_{epoch}_questions.json', per_question)
        f1 = scores['at_3']['evidence_f1']
        if f1 > best_score:
            best_score, best_epoch = f1, epoch
            if epoch:
                # Separate immutable epoch directories; never overwrite a good checkpoint.
                checkpoint = args.output / f'checkpoint_epoch_{epoch}'
                model.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)
        report['best_epoch'] = best_epoch
        report['best_f1_at_3'] = best_score
        report['selected_checkpoint'] = f'checkpoint_epoch_{best_epoch}' if best_epoch else None
        report['selection'] = 'fine_tuned' if best_epoch else 'pretrained_baseline'
        early_stop = should_stop(epoch, best_epoch, args.patience) and epoch < args.epochs
        report['epochs_completed'] = epoch
        report['complete'] = epoch == args.epochs or early_stop
        report['stop_reason'] = 'early_stopping' if early_stop else ('max_epochs' if report['complete'] else None)
        write_json(args.output / 'summary.json', report)
        print(json.dumps(record, indent=2), flush=True)
        if early_stop:
            print(f'Early stopping at epoch {epoch}', flush=True)
            break
    print(f'Selected epoch: {best_epoch}; F1@3: {best_score:.6f}', flush=True)


if __name__ == '__main__':
    main()
