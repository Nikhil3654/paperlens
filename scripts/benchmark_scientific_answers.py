"""Replay frozen evidence with rule-based or Hugging Face generative answering."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

from src.answer_writer import has_enough_evidence, write_brief_answer
from src.scientific_answer_evaluation import references_for, text_references, score_prediction, summarize
from src.scientific_evidence_selection import Policy, select
from src.scientific_failure_analysis import diagnose, paired_paper_bootstrap


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index(rows):
    result = {(r['paper_id'], r['question_id']): r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate paper/question IDs')
    return result


def load_inputs(annotations, evidence_dir, data):
    annotation = read_json(annotations)
    report = read_json(evidence_dir/'summary.json')
    manifest = read_json(data/'manifest.json')
    if (not report['complete'] or not report['baseline_parity']['matches'] or
        annotation['dataset_revision'] != report['dataset_revision'] or
        annotation['dataset_revision'] != manifest['revision'] or
        annotation['source_split'] != 'train' or annotation['scope'] != 'internal_validation' or
        report['data_sha256'] != manifest['sha256']):
        raise ValueError('Benchmark provenance mismatch')
    for filename, expected in manifest['sha256'].items():
        if hashlib.sha256((data/filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {filename}')
    gold = index(annotation['questions'])
    ranked = index(read_jsonl(evidence_dir/'ranked_evidence.jsonl'))
    validation = index(read_jsonl(data/'validation.jsonl'))
    oof = index(read_json(evidence_dir/'out_of_fold_questions.json'))
    if not (gold.keys() == ranked.keys() == validation.keys() == oof.keys()) or len(gold)!=253:
        raise ValueError('Question sets differ')
    if {k[0] for k in gold} != set(manifest['splits']['validation']):
        raise ValueError('Paper split differs')
    folds = {}
    for fold in report['calibration']['folds']:
        for paper in fold['audit_papers']:
            if paper in folds:
                raise ValueError('Overlapping held-out folds')
            folds[paper] = Policy(**fold['policy'])
    if set(folds) != {k[0] for k in gold}:
        raise ValueError('Fold scope differs')
    for key, row in ranked.items():
        if row['question'].strip() != gold[key]['question'].strip() or row['question'].strip() != validation[key]['question'].strip():
            raise ValueError('Question text differs')
        refs = text_references(references_for(gold[key]))
        if refs != validation[key]['evidence']:
            raise ValueError('Evidence references differ')
        chosen, depth = select(row['ranked20'],row['ranked40'],folds[key[0]])
        if [c['paragraph_id'] for c in chosen] != oof[key]['paragraph_ids'] or depth != oof[key]['depth']:
            raise ValueError('Out-of-fold replay mismatch')
        for c in row['ranked20'] + row['ranked40']:
            if c['paper_id'] != key[0]:
                raise ValueError('Out-of-scope candidate')
    return gold, ranked, folds, report


def configurations(row, refs, policy):
    a,b = row['ranked20'], row['ranked40']
    for k in (1,3,5):
        chosen,_ = select(a,b,Policy('fixed',k))
        yield f'fixed_top{k}', chosen
    chosen,_ = select(a,b,policy)
    yield 'adaptive_oof', chosen
    yield 'no_evidence', []
    # Diagnostic only: first nonempty text reference in dataset order.
    gold = next((r for r in text_references(refs) if r), [])
    yield 'gold_text', [{'text':p,'original_paragraph':p,'paragraph_id':f'gold_{i}'}
                        for i,p in enumerate(dict.fromkeys(gold))]


def rule_answer(question, chunks, configuration):
    # Preserve the application's relevance gate for actual retrieved evidence.
    mapped = [{**c,'rerank_score':c.get('logit', 1.0)} for c in chunks]
    if not has_enough_evidence(mapped):
        return 'Unanswerable'
    return write_brief_answer(question, mapped, include_citations=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('annotations','evidence','data','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--model',default='rule')
    p.add_argument('--revision',help='Exact Hugging Face model commit')
    p.add_argument('--quantization',choices=['none','4bit'],default='4bit')
    p.add_argument('--configurations',nargs='+',choices=['fixed_top1','fixed_top3','fixed_top5','adaptive_oof','no_evidence','gold_text'])
    p.add_argument('--limit',type=int,help='Smoke test only: first N sorted questions')
    p.add_argument('--resume',action='store_true',help='Resume only an identical interrupted run')
    args=p.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 253: p.error('Limit must be 1–253')
    gold,ranked,folds,report=load_inputs(args.annotations,args.evidence,args.data)
    if args.output.exists() and not args.resume: p.error('Use a new output directory or --resume')
    if args.resume and not args.output.is_dir(): p.error('Resume requires an existing run')
    fingerprints={str(path.name):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                  (args.annotations,args.evidence/'ranked_evidence.jsonl',args.evidence/'summary.json',
                   args.evidence/'out_of_fold_questions.json',args.data/'manifest.json')}
    settings=dict(model=args.model,revision=args.revision,quantization=args.quantization,
                  configurations=args.configurations,limit=args.limit,inputs=fingerprints)
    run_path=args.output/'run.json'
    if args.resume and read_json(run_path)!=settings: p.error('Resume configuration or inputs changed')
    if args.model=='rule':
        reader, model_info=rule_answer, {'model':'rule','citation_free':True,'gate':1.0,'max_chunks_read':4}
    else:
        if not args.revision: p.error('Supply a pinned model revision')
        from src.scientific_neural_reader import make_reader
        reader, model_info=make_reader(args.model,args.revision,args.quantization)
    args.output.mkdir(parents=True,exist_ok=args.resume)
    if not args.resume: run_path.write_text(json.dumps(settings,indent=2),encoding='utf-8')
    results={}
    completed=set()
    pred_path=args.output/'predictions.jsonl'
    if args.resume and pred_path.exists():
        for record in read_jsonl(pred_path):
            identity=(record['paper_id'],record['question_id'],record['configuration'])
            if identity in completed: raise ValueError('Duplicate resumed prediction')
            completed.add(identity)
            results.setdefault(record['configuration'],[]).append(record)
    questions=sorted(ranked.items())[:args.limit]
    with pred_path.open('a' if args.resume else 'w',encoding='utf-8') as f:
        for number,(key,row) in enumerate(questions,1):
            refs=references_for(gold[key]); text_gold=text_references(refs)
            for name,chunks in configurations(row,refs,folds[key[0]]):
                if args.configurations and name not in args.configurations: continue
                if (*key,name) in completed: continue
                start=perf_counter(); answer=reader(row['question'],chunks,name); elapsed=perf_counter()-start
                selected=[c['original_paragraph'] for c in chunks]
                # This is selector evidence, not reader-generated citations.
                record=dict(paper_id=key[0],question_id=key[1],configuration=name,
                            predicted_answer=answer,predicted_evidence=selected,answer_seconds=elapsed,
                            **score_prediction(answer,selected,refs),
                            **(diagnose([c['original_paragraph'] for c in row['ranked20']],
                                       [c['original_paragraph'] for c in row['ranked40']],selected,text_gold) if name not in ('gold_text','no_evidence') else {'diagnostic':'control'}))
                f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
                results.setdefault(name,[]).append(record)
            if number%25==0 or number==len(questions): print('Questions:',number,'/',len(questions),flush=True)
    if any(len(rows)!=len(questions) for rows in results.values()):
        raise ValueError('Incomplete prediction coverage')
    comparison={name:{**summarize(rows),'diagnostics':dict(Counter(r['diagnostic'] for r in rows))}
                for name,rows in results.items()}
    intervals={}
    if 'fixed_top3' in results:
        intervals={name:{m:paired_paper_bootstrap(results['fixed_top3'],rows,m)
                         for m in ('answer_f1','evidence_f1','text_evidence_f1')}
                   for name,rows in results.items() if name!='fixed_top3'}
    summary=dict(complete=True,scope='internal train-split development, not official test',smoke_run=args.limit is not None,
                 dataset_revision=report['dataset_revision'],model=model_info,inputs=fingerprints,
                 comparison=comparison,paired_paper_bootstrap=intervals,
                 notes=['Gold text is a diagnostic, not deployable. Evidence scores describe selector output, not verified reader citations.',
                        'Rule reader reads up to four chunks, with a gate of 1.0; gold context bypasses gate via neutral score.',
                        'OOF policies were calibrated on other folds, but upstream models were selected on these development papers.'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(comparison,indent=2))


if __name__=='__main__': main()
