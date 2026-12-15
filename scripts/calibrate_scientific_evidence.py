"""Collect frozen reranker logits and calibrate evidence policies on internal papers."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from scripts.evaluate_scientific_pipeline import checked_checkpoint, retrieve_pools
from scripts.prepare_scientific_ranking import make_ranker
from scripts.train_scientific_reranker import make_predictor
from src.scientific_embedding_training import validation_papers
from src.scientific_ranking_training import load_training_data
from src.scientific_ranking_data import EMBEDDING_MODEL, EMBEDDING_REVISION
from src.qasper_pilot import load_hf_rows
from src.scientific_evidence_selection import rank_candidates, calibrate


def verify_selection(selection, manifest, report, checkpoint):
    if (selection['dataset_revision'] != manifest['revision'] or
        selection['data_sha256'] != manifest['sha256'] or
        selection['retriever'] != dict(model=EMBEDDING_MODEL, revision=EMBEDDING_REVISION) or
        selection['default_candidate_depth'] != 20 or selection['experimental_answer_candidate_depth'] != 40):
        raise ValueError('Selection record does not match benchmark provenance')
    expected = selection['reranker']
    actual = dict(model=report['initial_model'], revision=report['initial_revision'], epoch=report['best_epoch'],
                  weights_sha256=hashlib.sha256((checkpoint/'model.safetensors').read_bytes()).hexdigest())
    if actual != expected:
        raise ValueError('Reranker checkpoint differs from selected model')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('data', 'reranker-run', 'selection', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = p.parse_args()
    if args.output.exists(): p.error('Choose a fresh output directory')
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    manifest, _, val = load_training_data(args.data)
    if manifest['smoke_run'] or len(val) != 253: p.error('Full internal validation required')
    checkpoint, model_report = checked_checkpoint(args.reranker_run, manifest, 'reranker')
    verify_selection(selection, manifest, model_report, checkpoint)
    import torch
    import transformers
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if args.device == 'cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    papers = validation_papers(load_hf_rows(manifest['revision']), manifest, val)
    if len(papers) != 88: raise ValueError('Unexpected validation scope')
    args.output.mkdir(parents=True)
    report = dict(complete=False, scope='internal train-split development; grouped policy cross-validation only',
                  dataset_revision=manifest['revision'], data_sha256=manifest['sha256'],
                  retriever=selection['retriever'], reranker=selection['reranker'],
                  device=args.device, torch=torch.__version__, transformers=transformers.__version__,
                  sentence_transformers=sentence_transformers.__version__, seed=42)
    def save():
        (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    save()
    embedder = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device=args.device, trust_remote_code=False)
    embedder.max_seq_length = 512
    start = time.perf_counter()
    pool = retrieve_pools(papers, make_ranker(embedder), 40)
    report['retrieval_seconds'] = time.perf_counter()-start
    del embedder
    if args.device == 'cuda': torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False).to(args.device)
    if model.config.num_labels != 1: raise ValueError('Expected one relevance logit')
    predict = make_predictor(model, tokenizer, args.device, 8, 512)
    rows = []
    start = time.perf_counter()
    with (args.output/'ranked_evidence.jsonl').open('w', encoding='utf-8') as f:
        for q in pool:
            # Separate depth passes preserve historical batch boundaries and ranking.
            ranked20 = rank_candidates(q['question'], q['candidates'][:20], predict)
            ranked40 = rank_candidates(q['question'], q['candidates'], predict)
            row = dict(question_id=q['question_id'], paper_id=q['paper_id'], question=q['question'],
                       ranked20=ranked20, ranked40=ranked40)
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
            rows.append({**row, 'evidence':q['evidence']})
    report['reranking_seconds_both_depths'] = time.perf_counter()-start
    report['calibration'], oof = calibrate(rows)
    actual = report['calibration']['out_of_fold']['baseline']['evidence_f1']
    expected = selection['metrics']['depth_20']['at_3']['evidence_f1']
    report['baseline_parity'] = dict(expected=expected, observed=actual, matches=abs(actual-expected)<=1e-6)
    (args.output/'out_of_fold_questions.json').write_text(json.dumps(oof, indent=2, allow_nan=False), encoding='utf-8')
    report['complete'] = True
    save()
    print(json.dumps({k:v for k,v in report['calibration'].items() if k not in ('folds','policy_grid')}, indent=2))
    print('Baseline parity:', report['baseline_parity'], flush=True)


if __name__ == '__main__':
    main()
