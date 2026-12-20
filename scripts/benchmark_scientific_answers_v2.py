"""Compare V2 retrieval contexts with the frozen Qwen3-14B reader.

Internal development only. The same reader, question set, chunk representation
and scoring are used for every configuration. No model training is performed.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter

from scripts.benchmark_scientific_answers import load_inputs
from scripts.benchmark_scientific_retrieval_v2 import (
    fingerprint, read_json, read_rows, lock, save_json, validate_pool,
)
from src.scientific_answer_evaluation import references_for, text_references, score_prediction, summarize
from src.scientific_evidence_selection import unique_paragraphs
from src.scientific_failure_analysis import coverage, paired_paper_bootstrap
from src.scientific_retrieval_v2 import ordered_ids, metrics_for

MODEL = 'Qwen/Qwen3-14B'
REVISION = '40c069824f4251a91eefaf281ebe4c544efd3e18'
QUANTIZATION = '4bit'
# Prespecified after retrieval-only exploratory analysis, before new answer inference.
CONFIGS = {
    'baseline_top5': ('minilm', 'dense', 20, 'fixed', 5),
    'baseline_top10': ('minilm', 'dense', 20, 'fixed', 10),
    'section40_top5': ('minilm', 'section_dense', 40, 'fixed', 5),
    'section40_top10': ('minilm', 'section_dense', 40, 'fixed', 10),
    'hybrid20_top10': ('minilm', 'hybrid', 20, 'fixed', 10),
    'qwen4b80_top5': ('qwen4b', 'dense', 80, 'fixed', 5),
    'qwen4b80_unique10': ('qwen4b', 'dense', 80, 'unique', 10),
}
PAIRWISE = {
    'baseline_top10': 'baseline_top5',
    'section40_top5': 'baseline_top5',
    'section40_top10': 'section40_top5',
    'hybrid20_top10': 'baseline_top10',
    'qwen4b80_top5': 'baseline_top5',
    'qwen4b80_unique10': 'baseline_top10',
}


def selected_chunks(row, config, scores):
    _, method, depth, policy, k = config
    by_id = {c['chunk_id']: c for c in row['chunks']}
    order = ordered_ids(row, method, depth, scores)
    ranked = [by_id[cid] for cid in order]
    selected = (unique_paragraphs(ranked)[:k] if policy == 'unique'
                else unique_paragraphs(ranked[:k]))
    return selected, ranked


def prepare(annotations, evidence, data, retrieval):
    gold, old, _, old_report = load_inputs(annotations, evidence, data)
    manifest = read_json(data/'manifest.json')
    run = read_json(retrieval/'run.json')
    selection_path = Path(__file__).resolve().parents[1]/'docs/scientific_retrieval_selection.json'
    selection = read_json(selection_path)
    if (run['smoke'] or run['dataset_revision'] != manifest['revision'] or
            run['data_sha256'] != manifest['sha256'] or run['selection'] != selection):
        raise ValueError('Retrieval V2 provenance mismatch')
    parity = read_json(retrieval/'baseline_parity.json')
    for depth in ('20','40'):
        p = parity['candidate_parity'][depth]
        if p['questions'] != 253 or p['same_order'] != 253:
            raise ValueError('Original retrieval baseline did not reproduce exactly')
    pools = read_rows(retrieval/'candidate_pools.jsonl', repair=False)
    by_question = {qid: key for key in gold for qid in [key[1]]}
    if len(by_question) != 253 or set(pools) != set(by_question) or set(run['question_ids']) != set(pools):
        raise ValueError('Question sets differ')
    sha = fingerprint(retrieval/'candidate_pools.jsonl')
    all_scores = {}
    revisions = read_json(retrieval/'model_revisions.json')
    for name in ('minilm','qwen4b'):
        folder = retrieval/name
        cfg = read_json(folder/'config.json')
        identity = selection['reranker'] if name == 'minilm' else revisions[name]
        if (cfg['pool_sha256'] != sha or cfg['identity'] != identity or
                read_json(folder/'complete.json')['questions'] != 253):
            raise ValueError(f'Incompatible scores: {name}')
        scored = read_rows(folder/'scores.jsonl', repair=False)
        if set(scored) != set(pools):
            raise ValueError(f'Missing scores: {name}')
        for qid, rec in scored.items():
            expected = {cid for method in cfg['methods']
                        for cid in pools[qid]['orders'][method][:cfg['depth']]}
            if set(rec['scores']) != expected or not all(math.isfinite(v) for v in rec['scores'].values()):
                raise ValueError(f'Invalid candidate scores: {name}/{qid}')
        all_scores[name] = scored
    # Validate selected paragraph IDs and exact-text metrics against the V2 export.
    desired = {config: name for name,config in CONFIGS.items()}
    saved = {}
    with (retrieval/'question_metrics.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            spec = tuple(r[k] for k in ('model','retriever','candidate_depth','policy','k'))
            if spec in desired:
                key = (r['question_id'], desired[spec])
                if key in saved:
                    raise ValueError('Duplicate retrieval metric record')
                saved[key] = r
    contexts = {}
    for qid, row in pools.items():
        key = by_question[qid]
        ref = gold[key]
        validate_pool(row, {'question_id':qid,'paper_id':key[0],'question':old[key]['question']})
        text_gold = text_references(references_for(ref))
        # Keep historical baseline chunk content/order exactly, not just paragraph IDs.
        original = unique_paragraphs(old[key]['ranked20'][:5])
        contexts[key] = {}
        for name, spec in CONFIGS.items():
            scores = all_scores[spec[0]][qid]['scores']
            chosen, ranked = selected_chunks(row,spec,scores)
            record = saved[qid,name]
            m = metrics_for(row,[c['chunk_id'] for c in ranked],text_gold,
                            spec[4],spec[3]=='unique')
            if any(record[k] != v for k,v in m.items()):
                raise ValueError(f'Failed retrieval-metric replay: {qid}/{name}')
            if name == 'baseline_top5':
                identity = lambda cs: [(c['chunk_id'],c['text'],c['original_paragraph']) for c in cs]
                if identity(chosen) != identity(original):
                    raise ValueError('Baseline context differs from original reader input')
            contexts[key][name] = (chosen, ranked)
    # Preserve exact historical prompt text, including whitespace.
    gold = {key:{**row, "question":old[key]["question"]} for key,row in gold.items()}
    return gold, contexts, old_report


def score_record(key, name, answer, chosen, pool, refs, elapsed):
    evidence = [c['original_paragraph'] for c in chosen]
    cg = coverage([c['original_paragraph'] for c in pool],text_references(refs))
    sg = coverage(evidence,text_references(refs))
    diagnosis = ('no_annotated_text' if cg is None else 'complete_reference_coverage' if sg == 1
                 else 'partial_reference_coverage' if sg else 'selection_miss' if cg else 'candidate_miss')
    return dict(paper_id=key[0],question_id=key[1],configuration=name,
                predicted_answer=answer,predicted_evidence=evidence,
                selected_chunk_ids=[c['chunk_id'] for c in chosen],
                selected_paragraph_ids=[c['paragraph_id'] for c in chosen],
                passages=len(chosen),context_chars=sum(len(c['text']) for c in chosen),
                pool_coverage=cg,selected_coverage=sg,diagnostic=diagnosis,
                answer_seconds=elapsed,**score_prediction(answer,evidence,refs))


def load_predictions(path, gold, contexts, keys):
    rows = {}
    if not path.exists():
        return rows
    # Repair a torn final line only, to support interruptions during Kaggle runs.
    with path.open('rb+') as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                f.truncate(start)
                break
            r = json.loads(line)
            key = (r['paper_id'],r['question_id'])
            name = r['configuration']
            identity = (*key,name)
            if key not in keys or name not in CONFIGS or identity in rows:
                raise ValueError('Unexpected or duplicate prediction')
            chosen,pool = contexts[key][name]
            check = score_record(key,name,r['predicted_answer'],chosen,pool,
                                 references_for(gold[key]),r['answer_seconds'])
            if r != check or not math.isfinite(r['answer_seconds']) or r['answer_seconds'] < 0:
                raise ValueError('Prediction does not match frozen context or scoring')
            rows[identity] = r
    return rows


def evaluate(gold, contexts, keys, output, reader):
    path = output/'predictions.jsonl'
    rows = load_predictions(path,gold,contexts,set(keys))
    with path.open('a',encoding='utf-8',newline='\n') as f:
        for i,key in enumerate(keys,1):
            refs = references_for(gold[key])
            for name in CONFIGS:
                identity = (*key,name)
                if identity in rows:
                    continue
                chosen,pool = contexts[key][name]
                start = perf_counter()
                answer = reader(gold[key]['question'],chosen,name)
                rec = score_record(key,name,answer,chosen,pool,refs,perf_counter()-start)
                f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
                f.flush()
                rows[identity] = rec
            if i%10 == 0 or i == len(keys):
                print(f'{i}/{len(keys)} questions, {len(rows)} answers',flush=True)
    return rows


def summarize_run(rows, keys):
    grouped = {name:[rows[(*key,name)] for key in keys] for name in CONFIGS}
    comparison = {
        name:{**summarize(rs),
              'mean_passages':sum(r['passages'] for r in rs)/len(rs),
              'mean_context_chars':sum(r['context_chars'] for r in rs)/len(rs),
              'diagnostics':dict(Counter(r['diagnostic'] for r in rs))}
        for name,rs in grouped.items()
    }
    pairs = {}
    for name,ref in PAIRWISE.items():
        pairs[name] = dict(reference=ref, **{
            m:paired_paper_bootstrap(grouped[ref],grouped[name],m,draws=4000)
            for m in ('answer_f1','evidence_f1','text_evidence_f1')})
    # Every experimental configuration also has a common fresh top-5 comparison.
    against_top5 = {name:paired_paper_bootstrap(grouped['baseline_top5'],rs,'answer_f1',draws=4000)
                    for name,rs in grouped.items() if name != 'baseline_top5'}
    return comparison,pairs,against_top5


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('annotations','evidence','data','retrieval','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--validate-only',action='store_true')
    args=p.parse_args()
    if not 0<=args.limit<=253:
        p.error('Limit must be 0 (full) or 1–253')
    gold,contexts,_=prepare(args.annotations,args.evidence,args.data,args.retrieval)
    print('Verified frozen inputs and all seven contexts for 253 questions.',flush=True)
    if args.validate_only:
        return
    keys=sorted(gold)
    if args.limit:
        keys=keys[:args.limit]
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    inputs={str(p):fingerprint(p) for p in (
        args.annotations,args.evidence/'summary.json',args.evidence/'ranked_evidence.jsonl',
        args.evidence/'out_of_fold_questions.json',args.data/'manifest.json',
        args.retrieval/'run.json',args.retrieval/'baseline_parity.json',
        args.retrieval/'candidate_pools.jsonl',args.retrieval/'question_metrics.jsonl',
        args.retrieval/'minilm/scores.jsonl',args.retrieval/'minilm/config.json',
        args.retrieval/'qwen4b/scores.jsonl',args.retrieval/'qwen4b/config.json')}
    # Key by stable semantic path suffix rather than absolute Kaggle dataset location.
    inputs=dict(zip(('annotations','evidence_summary','evidence_ranked','evidence_oof','manifest',
                     'retrieval_run','retrieval_parity','retrieval_pools','retrieval_metrics',
                     'minilm_scores','minilm_config','qwen4b_scores','qwen4b_config'),inputs.values()))
    root=Path(__file__).resolve().parents[1]
    implementation={n:fingerprint(root/n) for n in (
        'scripts/benchmark_scientific_answers_v2.py','scripts/benchmark_scientific_answers.py',
        'src/scientific_neural_reader.py','src/scientific_answer_evaluation.py',
        'src/scientific_failure_analysis.py','src/scientific_evidence_selection.py',
        'src/scientific_retrieval_v2.py','src/qasper_evaluation.py')}
    lock(output/'run.json',dict(model=MODEL,revision=REVISION,quantization=QUANTIZATION,
         smoke=bool(args.limit),questions=len(keys),configs={k:list(v) for k,v in CONFIGS.items()},
         inputs=inputs,implementation=implementation))
    rows=load_predictions(output/'predictions.jsonl',gold,contexts,set(keys))
    if len(rows)!=len(keys)*len(CONFIGS):
        from src.scientific_neural_reader import make_reader
        reader,info=make_reader(MODEL,REVISION,QUANTIZATION)
        lock(output/'reader.json',info)
        rows=evaluate(gold,contexts,keys,output,reader)
    info=read_json(output/'reader.json')
    comparison,pairs,common=summarize_run(rows,keys)
    save_json(output/'summary.json',dict(complete=True,scope='internal development; selection was exploratory',
              smoke_run=bool(args.limit),model=info,comparison=comparison,
              paired_paper_bootstrap=pairs,against_fresh_top5=common,
              historical_answer_f1=0.29620295039703154,
              fresh_minus_historical_top5=comparison['baseline_top5']['answer_f1']-0.29620295039703154,
              notes=['Historical score is a reference, not a contemporaneous control.',
                     'Evidence metrics score selected original paragraphs, not citations or semantic entailment.',
                     'Seven configurations were chosen on this development set; intervals are exploratory, not multiplicity-adjusted.']))
    print(json.dumps(comparison,indent=2))


if __name__=='__main__':
    main()
