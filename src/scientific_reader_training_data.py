"""Paper-disjoint, evidence-grounded supervised reader examples (CPU only)."""
from collections import Counter
import hashlib
import random
import re

from src.qasper_evaluation import _qas_items, raw_paragraphs
from src.qasper_pilot import build_corpus, _normalise_text
from src.scientific_answer_evaluation import references_for


def reader_paper_split(train_papers, *, seed=42, holdout=75):
    train_papers = list(train_papers)
    if len(set(train_papers)) != len(train_papers) or not 1 <= holdout < len(train_papers):
        raise ValueError('Invalid training-paper IDs or inner holdout')
    order = sorted(train_papers, key=lambda p: (hashlib.sha256(
        f'reader:{seed}:{p}'.encode()).hexdigest(), p))
    return {'train':order[holdout:], 'validation':order[:holdout]}


def align_evidence(evidence, raw):
    """Conservatively map each evidence string to one original source paragraph."""
    found = []
    for text in evidence:
        if 'FLOAT SELECTED' in text:
            return None
        exact = [pos for pos,value in raw.items() if value==text]
        norm = _normalise_text(text)
        matches = exact or [pos for pos,value in raw.items()
                            if norm and _normalise_text(value)==norm]
        if len(matches)!=1:
            return None
        if matches[0] not in found:
            found.append(matches[0])
    return found


def extractive_supported(annotation, paragraphs):
    hay = ' '.join(_normalise_text(x).casefold() for x in paragraphs)
    return all(_normalise_text(span) and _normalise_text(span).casefold() in hay
               for span in annotation['extractive_spans'])


def lexical_order(question, chunks):
    """Cheap same-paper lexical fallback; no model weights or labels required."""
    q = set(re.findall(r'\w+',question.casefold()))
    return sorted(chunks,key=lambda c: (-len(q & set(re.findall(r'\w+',c['text'].casefold()))),
                                         c['chunk_id']))


def context_rows(question, raw, corpus, mined, forbidden, positive_positions, *,
                 max_passages=10, max_chars=14000, seed=42):
    """Keep complete labelled paragraphs. Add unique, source-validated distractors."""
    by_pos = {(p['section_index'],p['paragraph_index']):p for p in corpus['paragraphs']}
    by_id = {c['chunk_id']:c for c in corpus['chunks']}
    positive = [{'paragraph_id':by_pos[pos]['paragraph_id'],'text':_normalise_text(raw[pos]),
                 'kind':'gold'} for pos in positive_positions]
    if len(positive)>max_passages or sum(len(p['text']) for p in positive)>max_chars:
        return None,None
    seen = {p['paragraph_id'] for p in positive}
    blocked = {by_pos[pos]['paragraph_id'] for pos in forbidden}
    distractors = []
    total = sum(len(p['text']) for p in positive)
    # Mined rows originate in the frozen train ranking dataset. Verify exact source.
    validated = []
    for row in mined:
        chunk = by_id.get(row['chunk_id'])
        if (chunk is None or row['paragraph_id']!=chunk['paragraph_id'] or
                row['text']!=chunk['text'] or row['paper_id']!=chunk['paper_id'] or
                row['question'].strip()!=question.strip()):
            raise ValueError('Mined training candidate does not match pinned source')
        if row['kind']=='hard_negative' and row['label']==0:
            validated.append((chunk,'mined_distractor'))
    ranked = validated + [(p,'lexical_distractor') for p in lexical_order(question,corpus['chunks'])]
    for chunk,kind in ranked:
        pid = chunk['paragraph_id']
        if pid in seen or pid in blocked:
            continue
        if len(positive)+len(distractors)>=max_passages:
            break
        if total+len(chunk['text'])>max_chars:
            continue
        seen.add(pid)
        distractors.append({'paragraph_id':pid,'text':chunk['text'],'kind':kind})
        total += len(chunk['text'])
    combined = positive+distractors
    random.Random(seed).shuffle(combined)
    return positive,combined


def prepare_paper(row, mined, *, seed=42, max_chars=14000):
    paper_id = str(row['id'])
    corpus = build_corpus([row],limit=1)
    raw = raw_paragraphs(row)
    questions = _qas_items(row['qas'])
    examples,counts = [],Counter(papers=1,questions=len(questions))
    seen=set()
    for qa in questions:
        qid = str(qa['question_id'])
        question = qa['question'].strip()
        if not qid or not question or qid in seen:
            raise ValueError('Invalid question ID/text')
        seen.add(qid)
        answers = qa['answers']['answer']
        refs = references_for(qa)
        none = [r['type']=='none' for r in refs]
        if any(none) and not all(none):
            counts['excluded_mixed_answerability']+=1
            continue
        if {r['answer'] for r in refs if r['type']=='boolean'}=={'Yes','No'}:
            counts['excluded_conflicting_boolean']+=1
            continue
        # Exclude normalized-equivalent paragraphs of every annotated text from distractors,
        # including evidence whose alignment is ambiguous.
        norms = {_normalise_text(t) for r in refs for t in r['evidence'] if _normalise_text(t)}
        forbidden = {pos for pos,text in raw.items() if _normalise_text(text) in norms}
        stable_seed = f'{seed}:{paper_id}:{qid}'
        target,kind,positions = None,None,[]
        if all(none):
            target,kind = 'Unanswerable','none'
        else:
            # First individually usable annotation (never merge competing annotators).
            for ann,ref in zip(answers,refs):
                if not ref['answer'].strip():
                    continue
                pos = align_evidence(ref['evidence'],raw)
                if not pos:
                    continue
                if ref['type']=='extractive' and not extractive_supported(ann,[raw[p] for p in pos]):
                    continue
                target,kind,positions = ref['answer'].strip(),ref['type'],pos
                break
            if target is None:
                counts['excluded_missing_or_unresolved_text_support']+=1
                continue
        clean,noisy = context_rows(question,raw,corpus,mined.get((paper_id,qid),[]),
                                   forbidden,positions,max_chars=max_chars,seed=stable_seed)
        if clean is None:
            counts['excluded_context_budget']+=1
            continue
        if kind=='none':
            # Only human-labelled unanswerable questions. No synthetic false negatives.
            if not noisy:
                counts['excluded_no_context']+=1
                continue
            variants = [('unanswerable_text5',noisy[:5])]
            if len(noisy)>5:
                variants.append(('unanswerable_text10',noisy))
        else:
            variants = [('gold_clean',clean)]
            if len(noisy)>len(clean):
                variants.append(('gold_with_distractors',noisy))
        for variant,chunks in variants:
            examples.append(dict(example_id=f'{paper_id}:{qid}:{variant}',paper_id=paper_id,
                                 question_id=qid,question=question,answer=target,answer_type=kind,
                                 variant=variant,chunks=chunks))
            counts['examples']+=1
            counts['variant_'+variant]+=1
            counts['type_'+kind]+=1
        counts['included_questions']+=1
    return examples,counts
