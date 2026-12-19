"""Run resumable, paper-scoped candidate and reranker comparisons.

All scores are internal development metrics, not official QASPER test results.
"""
import argparse
import csv
import hashlib
import math
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from src.scientific_retrieval_v2 import (
    DEPTHS, KS, METHODS, aggregate_metrics, build_paper_pools,
    metrics_for, ordered_ids, score_pool,
)
from src.scientific_ranking_training import load_training_data
from src.scientific_embedding_training import validation_papers
from src.scientific_ranking_data import EMBEDDING_MODEL, EMBEDDING_REVISION
from src.qasper_pilot import load_hf_rows
from scripts.prepare_scientific_ranking import make_ranker
from scripts.train_scientific_reranker import make_predictor
from scripts.evaluate_scientific_pipeline import checked_checkpoint
from scripts.calibrate_scientific_evidence import verify_selection

MODELS = {'bge': 'BAAI/bge-reranker-v2-m3',
          'qwen4b': 'Qwen/Qwen3-Reranker-4B',
          'qwen8b': 'Qwen/Qwen3-Reranker-8B'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def read_rows(path, repair=True):
    rows = {}
    if path.exists():
        # A crash can leave a torn final record. Refuse duplicate or corrupt
        # non-final records; discard only an incomplete final line.
        with path.open('rb+' if repair else 'rb') as f:
            while True:
                start = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b'\n'):
                    if not repair:
                        raise ValueError(f"Incomplete final record: {path}")
                    f.truncate(start)
                    break
                row = json.loads(line)
                qid = row['question_id']
                if qid in rows:
                    raise ValueError(f'Duplicate ID in {path}: {qid}')
                rows[qid] = row
    return rows


def append_row(path, row):
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()


def lock(path, config):
    if path.exists():
        if read_json(path) != config:
            raise ValueError(f'Run configuration changed: {path}. Use a fresh output directory.')
    else:
        save_json(path, config)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_context(args):
    manifest, _, val = load_training_data(args.data)
    if manifest['smoke_run'] or len(val) != 253:
        raise ValueError('Full frozen development dataset required')
    selection = read_json(args.selection)
    if (manifest['revision'] != selection['dataset_revision'] or
            manifest['sha256'] != selection['data_sha256']):
        raise ValueError('Frozen data provenance mismatch')
    if args.limit < 0 or args.limit > len(val):
        raise ValueError('Invalid limit')
    selected = sorted(val, key=lambda r: r['question_id'])
    selected = selected[:args.limit] if args.limit else selected
    return manifest, {r['question_id']: r for r in selected}, selection


def validate_pool(row, ref):
    if any(row[k] != ref[k] for k in ('question_id', 'paper_id', 'question')):
        raise ValueError('Pool question provenance mismatch')
    ids = {c['chunk_id'] for c in row['chunks']}
    if len(ids) != len(row['chunks']) or not ids or any(
            c['paper_id'] != ref['paper_id'] for c in row['chunks']):
        raise ValueError('Invalid paper chunks')
    if set(row['orders']) != set(METHODS) or any(
            len(order) != len(ids) or set(order) != ids for order in row['orders'].values()):
        raise ValueError('Invalid candidate order')


def retrieve(args, manifest, refs, selection, out):
    from sentence_transformers import SentenceTransformer
    path = out/'candidate_pools.jsonl'
    done = read_rows(path)
    if not set(done) <= set(refs):
        raise ValueError('Unexpected saved questions')
    for qid, row in done.items():
        validate_pool(row, refs[qid])
    if set(done) == set(refs):
        return
    papers = validation_papers(load_hf_rows(manifest['revision']), manifest,
                              list(load_training_data(args.data)[2]))
    if len(papers) != 88:
        raise ValueError('Unexpected validation paper count')
    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION,
                                device=args.device, trust_remote_code=False)
    model.max_seq_length = 512
    rank = make_ranker(model)
    for pid, chunks, questions in papers:
        chosen = [q for q in questions if q['question_id'] in refs and q['question_id'] not in done]
        if not chosen:
            continue
        for row in build_paper_pools(pid, chunks, chosen, rank):
            append_row(path, row)
            done[row['question_id']] = row
        print(f'Candidate pools: {len(done)}/{len(refs)}', flush=True)
    if set(done) != set(refs):
        raise ValueError('Missing candidate pools')


def predictor(args, manifest, selection):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if args.model == 'minilm':
        checkpoint, report = checked_checkpoint(args.reranker_run, manifest, 'reranker')
        verify_selection(selection, manifest, report, checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), local_files_only=True).to(args.device)
        return make_predictor(model, tokenizer, args.device, 8, 512)
    if args.model == 'bge':
        tokenizer = AutoTokenizer.from_pretrained(MODELS[args.model], revision=args.revision)
        dtype = torch.float16 if args.device == 'cuda' else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            MODELS[args.model], revision=args.revision, torch_dtype=dtype).to(args.device)
        if model.config.num_labels != 1:
            raise ValueError('Expected one relevance logit')
        return make_predictor(model, tokenizer, args.device, args.batch, args.max_length)
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if args.device != 'cuda':
        raise ValueError('Qwen reranking requires CUDA for this configuration')
    tokenizer = AutoTokenizer.from_pretrained(MODELS[args.model], revision=args.revision,
                                              padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[args.model], revision=args.revision, device_map='auto',
        torch_dtype=torch.float16, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    model.eval()
    yes, no = (tokenizer.encode(x, add_special_tokens=False) for x in ('yes', 'no'))
    if len(yes) != 1 or len(no) != 1:
        raise ValueError('Unexpected yes/no tokenization')
    prefix = tokenizer.encode(
        '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n',
        add_special_tokens=False)
    suffix = tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                              add_special_tokens=False)
    instruction = 'Given a scientific question, retrieve relevant evidence passages that answer the question.'
    def predict(pairs):
        result = []
        for start in range(0, len(pairs), args.batch):
            encoded = []
            for q, passage in pairs[start:start+args.batch]:
                query = tokenizer.encode(f'<Instruct>: {instruction}\n<Query>: {q}\n<Document>: ',
                                         add_special_tokens=False)
                room = args.max_length-len(prefix)-len(suffix)-len(query)
                if room <= 0:
                    raise ValueError('Query exceeds available context')
                doc = tokenizer.encode(passage, add_special_tokens=False)[:room]
                encoded.append(prefix+query+doc+suffix)
            inputs = tokenizer.pad({'input_ids': encoded}, padding=True, return_tensors='pt')
            inputs = inputs.to(model.get_input_embeddings().weight.device)
            with torch.inference_mode():
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            result.extend((logits[:, yes[0]]-logits[:, no[0]]).cpu().tolist())
        return result
    return predict


def rerank(args, manifest, refs, selection, out, pools):
    methods = METHODS if args.model == 'minilm' else ('dense',)
    model_dir = out/args.model
    model_dir.mkdir(exist_ok=True)
    if args.model == 'minilm':
        checkpoint, report = checked_checkpoint(args.reranker_run, manifest, 'reranker')
        verify_selection(selection, manifest, report, checkpoint)
        identity = selection['reranker']
    else:
        if not re.fullmatch(r'[0-9a-f]{40}', args.revision or ''):
            raise ValueError('Provide immutable model revision')
        identity = dict(model=MODELS[args.model], revision=args.revision)
    depth = max(len(row['chunks']) for row in pools.values()) if args.model == 'minilm' else 80
    lock(model_dir/'config.json', dict(identity=identity, methods=list(methods), depth=depth,
         batch=8 if args.model == 'minilm' else args.batch,
         max_length=512 if args.model == 'minilm' else args.max_length,
         device=args.device, pool_sha256=fingerprint(out/'candidate_pools.jsonl'),
         runtime=runtime_versions(), implementation=implementation_hash()))
    path = model_dir/'scores.jsonl'
    done = read_rows(path)
    if not set(done) <= set(refs):
        raise ValueError('Unexpected score records')
    def valid_scores(row, rec):
        expected = {cid for method in methods for cid in row['orders'][method][:depth]}
        if set(rec['scores']) != expected or any(not math.isfinite(v) for v in rec['scores'].values()):
            raise ValueError('Incomplete or invalid score record')
    for qid, rec in done.items():
        valid_scores(pools[qid], rec)
    if set(done) != set(refs):
        predict = predictor(args, manifest, selection)
        for qid, row in pools.items():
            if qid in done:
                continue
            start = time.perf_counter()
            scores = score_pool(row, methods, predict, depth=depth)
            rec = dict(question_id=qid, scores=scores, seconds=time.perf_counter()-start)
            valid_scores(row, rec)
            append_row(path, rec)
            done[qid] = rec
            print(f'{args.model}: {len(done)}/{len(refs)} ({len(scores)} pairs)', flush=True)
    save_json(model_dir/'complete.json', dict(questions=len(done), pairs=sum(
        len(r['scores']) for r in done.values()), seconds=sum(r['seconds'] for r in done.values())))


def report(args, refs, out, pools):
    groups = defaultdict(list)
    for qid, row in pools.items():
        ref = refs[qid]['evidence']
        for method in METHODS:
            for depth in (*DEPTHS, 'full'):
                n = len(row['chunks']) if depth == 'full' else depth
                groups[('candidate', method, depth, 'pool', 0)].append(
                    metrics_for(row, ordered_ids(row, method, n), ref))
    for model in ('minilm', *MODELS):
        folder = out/model
        if not (folder/'complete.json').is_file():
            continue
        config = read_json(folder/'config.json')
        if config['pool_sha256'] != fingerprint(out/'candidate_pools.jsonl'):
            raise ValueError('Scores reference a different pool')
        scores = read_rows(folder/'scores.jsonl')
        if set(scores) != set(refs):
            raise ValueError('Missing reranker scores')
        for qid, row in pools.items():
            ref = refs[qid]['evidence']
            for method in config['methods']:
                depths = (*DEPTHS, 'full') if model == 'minilm' else DEPTHS
                for depth in depths:
                    n = len(row['chunks']) if depth == 'full' else depth
                    order = ordered_ids(row, method, n, scores[qid]['scores'])
                    for k in KS:
                        for policy in ('fixed', 'unique'):
                            result = metrics_for(row, order, ref, k, policy == 'unique')
                            key = (model, method, depth, policy, k)
                            groups[key].append(result)
    table = []
    with (out/'question_metrics.jsonl').open('w', encoding='utf-8') as f:
        for key, rows in groups.items():
            fields = dict(zip(('model', 'retriever', 'candidate_depth', 'policy', 'k'), key))
            table.append({**fields, **aggregate_metrics(rows)})
            for row in rows:
                f.write(json.dumps({**fields, **row}, allow_nan=False)+'\n')
    with (out/'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    save_json(out/'comparison.json', table)
    # Reproduce the exact old fixed top-5 metrics from saved evidence when available.
    if args.frozen_evidence:
        old = read_rows(args.frozen_evidence/'ranked_evidence.jsonl', repair=False)
        if not set(refs) <= set(old):
            raise ValueError('Frozen evidence missing validation question')
        parity = []
        for qid, row in pools.items():
            frozen = old[qid]
            if any(frozen[k] != refs[qid][k] for k in ('question_id', 'paper_id', 'question')):
                raise ValueError('Frozen evidence question mismatch')
            for depth in (20, 40):
                previous = sorted(frozen[f'ranked{depth}'], key=lambda c: c['retrieval_rank'])
                ids = [c['chunk_id'] for c in previous]
                current = row['orders']['dense'][:depth]
                parity.append(dict(question_id=qid, depth=depth,
                                   same_set=set(ids)==set(current), same_order=ids==current))
        frozen_metrics = {}
        for k in (1, 3, 5):
            scored = []
            for qid in refs:
                previous = old[qid]['ranked20']
                row = {**pools[qid], 'chunks': previous}
                scored.append(metrics_for(row, [c['chunk_id'] for c in previous],
                                          refs[qid]['evidence'], k))
            frozen_metrics[str(k)] = aggregate_metrics(scored)
        summary = {str(d): dict(same_set=sum(p['same_set'] for p in parity if p['depth']==d),
                               same_order=sum(p['same_order'] for p in parity if p['depth']==d),
                               questions=len(refs)) for d in (20,40)}
        reranked = {str(k): next((r for r in table if r['model']=='minilm'
                    and r['retriever']=='dense' and r['candidate_depth']==20
                    and r['policy']=='fixed' and r['k']==k), None) for k in (1,3,5)}
        save_json(out/'baseline_parity.json', dict(candidate_parity=summary,
                  frozen_fixed_topk=frozen_metrics, rerun_fixed_topk=reranked,
                  per_question=parity))
    print(f'Exported {len(table)} configurations', flush=True)


def runtime_versions():
    from importlib.metadata import version, PackageNotFoundError
    output = {}
    for name in ('torch', 'transformers', 'sentence-transformers', 'faiss-cpu',
                 'datasets', 'bitsandbytes', 'accelerate'):
        try:
            output[name] = version(name)
        except PackageNotFoundError:
            output[name] = None
    return output


def implementation_hash():
    root = Path(__file__).resolve().parents[1]
    files = ('scripts/benchmark_scientific_retrieval_v2.py', 'src/scientific_retrieval_v2.py',
             'src/qasper_evaluation.py', 'scripts/prepare_scientific_ranking.py',
             'src/scientific_embedding_training.py', 'scripts/train_scientific_reranker.py',
             'src/qasper_pilot.py', 'src/scientific_ranking_data.py')
    return {name: fingerprint(root/name) for name in files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('retrieve', 'rerank', 'report'), required=True)
    for name in ('data', 'selection', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--reranker-run', type=Path)
    p.add_argument('--frozen-evidence', type=Path)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--model', choices=('minilm', *MODELS), default='minilm')
    p.add_argument('--revision')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--max-length', type=int, default=1024)
    args = p.parse_args()
    if args.batch < 1 or args.max_length < 128:
        p.error('Invalid inference settings')
    manifest, refs, selection = load_context(args)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    lock(out/'run.json', dict(dataset_revision=manifest['revision'], data_sha256=manifest['sha256'],
         selection=selection, question_ids=sorted(refs), smoke=bool(args.limit),
         scope='internal paper-scoped development; not held-out or Answer F1',
         device=args.device, runtime=runtime_versions(), implementation=implementation_hash()))
    if args.stage == 'retrieve':
        retrieve(args, manifest, refs, selection, out)
        return
    pools = read_rows(out/'candidate_pools.jsonl')
    if set(pools) != set(refs):
        raise ValueError('Run retrieve stage to completion first')
    for qid, row in pools.items():
        validate_pool(row, refs[qid])
    if args.stage == 'rerank':
        if args.model == 'minilm' and not args.reranker_run:
            p.error('--reranker-run required for MiniLM')
        rerank(args, manifest, refs, selection, out, pools)
    else:
        report(args, refs, out, pools)


if __name__ == '__main__':
    main()
