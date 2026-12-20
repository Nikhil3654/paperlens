"""Paired, prompt-only scientific reader calibration on frozen Answering V2 contexts."""
import argparse
import csv
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from scripts.benchmark_scientific_answers_v2 import MODEL, REVISION, QUANTIZATION, prepare, score_record
from scripts.benchmark_scientific_retrieval_v2 import fingerprint, lock, save_json, read_json
from src.scientific_answer_evaluation import references_for, summarize
from src.scientific_failure_analysis import paired_paper_bootstrap
from src.scientific_reader_calibration import (
    CONTEXTS, DIRECT, STRATEGIES, direct_messages, review_messages,
    choose_review, needs_abstention_review,
)

NAMES = tuple(f'{c}__{s}' for c in CONTEXTS for s in STRATEGIES)
HISTORICAL_F1 = {'section40_top5': 0.2981616176917599,
                 'qwen4b80_unique10': 0.3111817032756781}


def identity(key, context, strategy):
    return (*key, f'{context}__{strategy}')


def reference_type(refs):
    # Fixed across models; the historical per-prediction winning-reference type is not.
    types = set(r['type'] for r in refs)
    return next(iter(types)) if len(types) == 1 else 'mixed'


def record(key, context, strategy, answer, seconds, calls, draft, revision, revision_seconds,
           chosen, pool, refs):
    result = score_record(key, f'{context}__{strategy}', answer, chosen, pool, refs, seconds)
    return {**result, 'context': context, 'strategy': strategy,
            'reference_type': reference_type(refs),
            'reference_answerability': ('answerable' if all(ref['type']!='none' for ref in refs)
                                        else 'unanswerable' if all(ref['type']=='none' for ref in refs)
                                        else 'mixed'),
            'answer_words': len(answer.split()),
            'generation_calls': calls, 'draft_answer': draft,
            'review_answer': revision, 'review_seconds': revision_seconds}


def check_seconds(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('Invalid inference time')


def validate_row(r, key, gold, contexts, seen):
    context, strategy = r['context'], r['strategy']
    if context not in CONTEXTS or strategy not in STRATEGIES:
        raise ValueError('Unknown context or strategy')
    chosen, pool = contexts[key][context]
    refs = references_for(gold[key])
    check_seconds(r['answer_seconds'])
    check_seconds(r['review_seconds'])
    if strategy in DIRECT:
        expected = record(key, context, strategy, r['predicted_answer'],
                          r['answer_seconds'], 1, None, None, 0, chosen, pool, refs)
    else:
        d = seen[identity(key, context, 'type_aware')]
        draft, dt = d['predicted_answer'], d['answer_seconds']
        if strategy == 'self_review':
            revision = r['review_answer']
            expected = record(key, context, strategy, choose_review(draft, revision),
                              dt+r['review_seconds'], 2, draft, revision,
                              r['review_seconds'], chosen, pool, refs)
        else:
            sr = seen[identity(key, context, 'self_review')]
            reviewed = needs_abstention_review(draft)
            expected = record(key, context, strategy,
                              sr['predicted_answer'] if reviewed else draft,
                              sr['answer_seconds'] if reviewed else dt,
                              2 if reviewed else 1, draft,
                              sr['review_answer'] if reviewed else None,
                              sr['review_seconds'] if reviewed else 0, chosen, pool, refs)
    if r != expected:
        raise ValueError(f'Prediction/provenance mismatch: {key}/{context}/{strategy}')


def load_rows(path, gold, contexts, keys):
    rows = {}
    if not path.exists():
        return rows
    with path.open('rb+') as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                f.truncate(pos)
                break
            r = json.loads(line)
            key = (r['paper_id'], r['question_id'])
            iid = (*key, r['configuration'])
            if key not in keys or iid in rows or r['configuration'] not in NAMES:
                raise ValueError('Unexpected or duplicate prediction')
            validate_row(r, key, gold, contexts, rows)
            rows[iid] = r
    return rows


def evaluate(gold, contexts, keys, path, generate, checkpoint=None):
    rows = load_rows(path, gold, contexts, set(keys))
    def timed(messages):
        start = perf_counter()
        value = generate(messages)
        if not isinstance(value, str):
            raise TypeError('Reader must return a string')
        return value, perf_counter()-start
    with path.open('a', encoding='utf-8', newline='\n') as f:
        for i, key in enumerate(keys, 1):
            question = gold[key]['question']
            refs = references_for(gold[key])
            for context in CONTEXTS:
                chosen, pool = contexts[key][context]
                # Prompts receive only question, chosen chunks and (when applicable) a generated draft.
                for strategy in STRATEGIES:
                    iid = identity(key, context, strategy)
                    if iid in rows:
                        continue
                    if strategy in DIRECT:
                        answer, seconds = timed(direct_messages(question, chosen, strategy))
                        r = record(key, context, strategy, answer, seconds, 1, None, None, 0,
                                   chosen, pool, refs)
                    else:
                        d = rows[identity(key, context, 'type_aware')]
                        draft, dt = d['predicted_answer'], d['answer_seconds']
                        if strategy == 'self_review':
                            review, rt = timed(review_messages(question, chosen, draft))
                            r = record(key, context, strategy, choose_review(draft, review),
                                       dt+rt, 2, draft, review, rt, chosen, pool, refs)
                        else:
                            # Counterfactual conditional policy reuses the exact same review generation.
                            sr = rows[identity(key, context, 'self_review')]
                            eligible = needs_abstention_review(draft)
                            r = record(key, context, strategy,
                                       sr['predicted_answer'] if eligible else draft,
                                       sr['answer_seconds'] if eligible else dt,
                                       2 if eligible else 1, draft,
                                       sr['review_answer'] if eligible else None,
                                       sr['review_seconds'] if eligible else 0, chosen, pool, refs)
                    validate_row(r, key, gold, contexts, rows)
                    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n')
                    f.flush()
                    rows[iid] = r
            if checkpoint is not None and (i % 25 == 0 or i == len(keys)):
                checkpoint()
            if i % 10 == 0 or i == len(keys):
                print(f'{i}/{len(keys)} questions, {len(rows)} strategy predictions', flush=True)
    return rows


def details(rows):
    answerable = [r for r in rows if r['reference_answerability']=='answerable']
    unanswerable = [r for r in rows if r['reference_answerability']=='unanswerable']
    complete = [r for r in rows if r['diagnostic']=='complete_reference_coverage']
    result = summarize(rows)
    groups = {}
    for kind in ('extractive','abstractive','boolean','none','mixed'):
        subset = [r for r in rows if r['reference_type']==kind]
        answered = [r for r in subset if not r['abstained'] and r['predicted_answer'].strip()]
        groups[kind] = dict(questions=len(subset),
                            f1=mean(r['answer_f1'] for r in subset) if subset else None,
                            median_answer_words=median(r['answer_words'] for r in answered) if answered else None)
    result.update(answerable_questions=len(answerable), unanswerable_questions=len(unanswerable),
                  false_abstentions=sum(r['abstained'] for r in answerable),
                  missed_abstentions=sum(not r['abstained'] for r in unanswerable),
                  empty_predictions=sum(not r['predicted_answer'].strip() for r in rows),
                  complete_coverage_questions=len(complete),
                  complete_coverage_zero_f1=sum(r['answer_f1']==0 for r in complete),
                  complete_coverage_false_abstention=sum(r['abstained'] and r['reference_answerability']=='answerable' for r in complete),
                  mean_generation_calls=mean(r['generation_calls'] for r in rows),
                  fixed_reference_type=groups)
    return result


def summarize_run(rows, keys, draws=4000):
    groups = {name:[rows[(*key,name)] for key in keys] for name in NAMES}
    comparison = {name:details(rs) for name,rs in groups.items()}
    paired = {}
    for context in CONTEXTS:
        base = groups[f'{context}__original']
        for strategy in STRATEGIES[1:]:
            name = f'{context}__{strategy}'
            paired[name] = paired_paper_bootstrap(base, groups[name], 'answer_f1', draws=draws)
    # Fixed common control for comparing any method with the strongest previous context.
    common = {name:paired_paper_bootstrap(groups['qwen4b80_unique10__original'],rs,
                                         'answer_f1', draws=draws)
              for name,rs in groups.items() if name!='qwen4b80_unique10__original'}
    drift = {c:comparison[f'{c}__original']['answer_f1']-HISTORICAL_F1[c] for c in CONTEXTS}
    return comparison, paired, common, drift


def archive_results(output, archive):
    archive = archive.resolve()
    output = output.resolve()
    if output in archive.parents or archive == output:
        raise ValueError('Archive must be outside the results directory')
    archive.parent.mkdir(parents=True,exist_ok=True)
    temp = archive.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file() and not path.name.endswith('.tmp'):
                z.write(path,path.relative_to(output))
    temp.replace(archive)
    print(f'Checkpoint saved: {archive}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('annotations','evidence','data','retrieval','output'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--archive', type=Path, help='Optional resumable ZIP checkpoint, updated every 25 questions')
    args = p.parse_args()
    if not 0 <= args.limit <= 253:
        p.error('Limit must be 0 or 1–253')
    gold, contexts, _ = prepare(args.annotations, args.evidence, args.data, args.retrieval)
    print('Validated all frozen contexts on 253 questions.', flush=True)
    if args.validate_only:
        return
    keys = sorted(gold)
    if args.limit:
        keys = keys[:args.limit]
    root = Path(__file__).resolve().parents[1]
    sources = {
        'annotations':args.annotations, 'manifest':args.data/'manifest.json',
        **{'evidence/'+name:args.evidence/name for name in
           ('summary.json','out_of_fold_questions.json','ranked_evidence.jsonl')},
        **{'retrieval/'+name:args.retrieval/name for name in
           ('run.json','candidate_pools.jsonl','question_metrics.jsonl','baseline_parity.json',
            'model_revisions.json','minilm/config.json','minilm/scores.jsonl',
            'qwen4b/config.json','qwen4b/scores.jsonl')},
    }
    implementation = {name:fingerprint(root/name) for name in (
        'scripts/benchmark_scientific_reader_calibration.py','src/scientific_reader_calibration.py',
        'scripts/benchmark_scientific_answers_v2.py','scripts/benchmark_scientific_answers.py',
        'src/scientific_neural_reader.py','src/scientific_answer_evaluation.py',
        'src/scientific_failure_analysis.py','src/scientific_retrieval_v2.py',
        'src/scientific_evidence_selection.py','src/qasper_evaluation.py')}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    lock(output/'run.json',dict(model=MODEL, revision=REVISION, quantization=QUANTIZATION,
         questions=len(keys), smoke=bool(args.limit), names=list(NAMES),
         inputs={k:fingerprint(v) for k,v in sources.items()}, implementation=implementation))
    path = output/'predictions.jsonl'
    rows = load_rows(path,gold,contexts,set(keys))
    if len(rows) != len(keys)*len(NAMES):
        from src.scientific_reader_calibration import make_generator
        generate, info = make_generator(MODEL,REVISION,QUANTIZATION)
        lock(output/'reader.json',info)
        checkpoint = (lambda:archive_results(output,args.archive)) if args.archive else None
        rows = evaluate(gold,contexts,keys,path,generate,checkpoint=checkpoint)
    if len(rows) != len(keys)*len(NAMES):
        raise ValueError('Incomplete prediction coverage')
    comparison, paired, common, drift = summarize_run(rows,keys)
    save_json(output/'summary.json',dict(complete=True, smoke_run=bool(args.limit),
              scope='exploratory internal development', model=read_json(output/'reader.json'),
              comparison=comparison, paired_same_context=paired,
              paired_against_best_previous_context=common,
              historical_f1=HISTORICAL_F1, fresh_minus_historical=drift if not args.limit else None,
              notes=['The two contexts are fixed. Evidence metrics describe selected paragraphs.',
                     'Reference types are fixed across predictions for descriptive subgroup analysis.',
                     'Same-model review is not a verified citation or independent entailment check.',
                     'Conditional review reuses review outcomes, but latency/call counts include only its own calls.',
                     'Paired intervals are exploratory, not adjusted for multiple comparisons.']))
    with (output/'comparison.csv').open('w',encoding='utf-8',newline='') as f:
        cols = ['configuration','answer_f1','exact_match','answerability_accuracy',
                'false_abstentions','missed_abstentions','complete_coverage_zero_f1',
                'empty_predictions','mean_generation_calls','mean_answer_seconds']
        writer = csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for name,result in comparison.items():
            writer.writerow({**{'configuration':name},**{k:result[k] for k in cols[1:]}})
    if args.archive:
        archive_results(output,args.archive)
    print(json.dumps(comparison,indent=2))


if __name__ == '__main__':
    main()
