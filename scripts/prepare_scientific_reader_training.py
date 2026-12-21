"""Prepare QASPER reader SFT pairs without GPU inference or evaluation-paper leakage."""
import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from src.qasper_pilot import DEFAULT_REVISION, load_hf_rows
from src.scientific_ranking_data import split_papers, validate_pinned_pilot
from src.scientific_reader_training_data import reader_paper_split, prepare_paper
from src.scientific_reader_calibration import direct_messages
from src.scientific_input_bundles import fingerprint


def validate_ranking_manifest(ranking, source):
    m=json.loads((ranking/'manifest.json').read_text(encoding='utf-8'))
    if (m['revision']!=DEFAULT_REVISION or m.get('source_split')!='train' or
            m.get('smoke_run') or m['selected']!={k:m['splits'][k] for k in ('train','validation')}):
        raise ValueError('Expected the complete pinned scientific ranking dataset')
    validate_pinned_pilot(source)
    expected=split_papers(source,seed=m['seed'])
    if m['splits']!=expected or {k:len(v) for k,v in expected.items()}!={'pilot':50,'validation':88,'train':750}:
        raise ValueError('Frozen ranking split mismatch')
    for file,sha in m['sha256'].items():
        if fingerprint(ranking/file)!=sha:
            raise ValueError(f'Ranking input checksum mismatch: {file}')
    return m


def load_mined(ranking, allowed):
    result=defaultdict(list)
    with (ranking/'train.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['paper_id'] not in allowed:
                raise ValueError('Non-training paper in mined candidates')
            result[(row['paper_id'],row['question_id'])].append(row)
    return result


def write_dataset(source, ranking, output, *, seed=42, max_papers=0, max_chars=14000):
    m=validate_ranking_manifest(ranking,source)
    split=reader_paper_split(m['splits']['train'],seed=seed,holdout=75)
    selected={k:v[:max_papers] if max_papers else v for k,v in split.items()}
    forbidden=set(m['splits']['pilot'])|set(m['splits']['validation'])
    if set(split['train'])&set(split['validation']) or (set(split['train'])|set(split['validation']))&forbidden:
        raise ValueError('Reader paper split leakage')
    mined=load_mined(ranking,set(m['splits']['train']))
    by_paper={str(row['id']):row for row in source}
    output=Path(output)
    if output.exists():
        raise FileExistsError('Output exists; choose a fresh folder')
    output.parent.mkdir(parents=True,exist_ok=True)
    stats,hashes={},{}
    with tempfile.TemporaryDirectory(prefix='reader-sft-',dir=output.parent) as temp:
        folder=Path(temp)/'dataset'
        folder.mkdir()
        used_ids=set()
        for group,ids in selected.items():
            totals=Counter()
            path=folder/f'{group}.jsonl'
            with path.open('w',encoding='utf-8',newline='\n') as f:
                for i,pid in enumerate(ids,1):
                    examples,counts=prepare_paper(by_paper[pid],mined,seed=seed,max_chars=max_chars)
                    totals.update(counts)
                    for row in examples:
                        if row['example_id'] in used_ids or row['paper_id']!=pid:
                            raise ValueError('Duplicate or out-of-scope reader supervision')
                        used_ids.add(row['example_id'])
                        # Actual training prompt never contains answer type, gold flags or IDs.
                        messages=direct_messages(row['question'],row['chunks'],'type_aware')
                        messages.append({'role':'assistant','content':row['answer']})
                        f.write(json.dumps({**row,'messages':messages},ensure_ascii=False,allow_nan=False)+'\n')
                    if i%50==0 or i==len(ids):
                        print(f'{group}: {i}/{len(ids)} papers, {totals["examples"]} examples',flush=True)
            if not totals['examples']:
                raise ValueError(f'Empty reader {group} dataset')
            stats[group]=dict(totals)
            hashes[path.name]=fingerprint(path)
        manifest=dict(dataset='allenai/qasper',source_split='train',revision=DEFAULT_REVISION,
                      ranking_manifest_sha256=fingerprint(ranking/'manifest.json'),
                      ranking_data_sha256=m['sha256'],seed=seed,reader_splits=split,selected=selected,
                      excluded_papers={'pilot':m['splits']['pilot'],'internal_evaluation':m['splits']['validation']},
                      smoke_run=bool(max_papers),max_context_chars=max_chars,context_passages=10,
                      prompt='type_aware',statistics=stats,sha256=hashes,
                      implementation={name:fingerprint(Path(__file__).resolve().parents[1]/name) for name in (
                          'scripts/prepare_scientific_reader_training.py','src/scientific_reader_training_data.py',
                          'src/scientific_reader_calibration.py','src/scientific_neural_reader.py',
                          'src/qasper_pilot.py','src/qasper_evaluation.py','src/scientific_answer_evaluation.py')},
                      notes=['Reader validation is a 75-paper holdout inside the 750 ranking training papers.',
                             'Ground truth from one usable annotation; noisy variants retain all aligned evidence.',
                             'Mined/lexical distractors are unannotated, not guaranteed irrelevant.',
                             'Unanswerable examples require unanimous annotation; no synthetic negatives.',
                             'Character budgets are preliminary; exact tokenizer sizing and completion masking happen at training.'])
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        os.rename(folder,output)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ranking',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-papers',type=int,default=0,help='Smoke test per split, zero for full')
    p.add_argument('--max-context-chars',type=int,default=14000)
    args=p.parse_args()
    if args.max_papers<0 or args.max_context_chars<1000:
        p.error('Invalid limits')
    m=write_dataset(load_hf_rows(DEFAULT_REVISION),args.ranking,args.output,
                    seed=args.seed,max_papers=args.max_papers,max_chars=args.max_context_chars)
    print(json.dumps(m['statistics'],indent=2))
    print('Saved:',args.output,flush=True)


if __name__=='__main__':
    main()
