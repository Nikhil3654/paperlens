import unittest
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from src.scientific_reader_training_data import (
    reader_paper_split, align_evidence, prepare_paper,
)
from src.scientific_reader_calibration import direct_messages
from src.qasper_pilot import build_corpus


def answer(*, spans=(), evidence=(), none=False, yes_no=None, free=''):
    return dict(unanswerable=none,extractive_spans=list(spans),free_form_answer=free,
                yes_no=yes_no,evidence=list(evidence))


def question(id, q, answers):
    return dict(question_id=id,question=q,answers={'answer':answers})


def paper():
    return dict(id='p',title='Example',abstract='The paper studies models.',
                full_text={'section_name':['Methods','Results'],
                           'paragraphs':[['Two models are studied.','The corpus uses 20 samples.'],
                                         ['The system reached 92 percent accuracy.','The baseline uses 10 samples.']]},
                qas=[
                    question('q1','How many samples does the corpus use?',
                             [answer(spans=['20 samples'],evidence=['The corpus uses 20 samples.'])]),
                    question('q2','What was the GPU temperature?',
                             [answer(none=True)]),
                    question('q3','What is the figure?',
                             [answer(spans=['a graph'],evidence=['FLOAT SELECTED: FIGREF'])]),
                    question('q4','What is the corpus size?',
                             [answer(spans=['30 samples'],evidence=['The corpus uses 20 samples.'])]),
                    question('q5','Was the experiment completed?',
                             [answer(none=True),answer(yes_no=True,evidence=['Two models are studied.'])]),
                ])


class ReaderDatasetTests(unittest.TestCase):
    def test_split_is_disjoint_and_deterministic(self):
        ids=[str(i) for i in range(750)]
        result=reader_paper_split(ids)
        self.assertEqual(result,reader_paper_split(reversed(ids)))
        self.assertEqual(len(result['train']),675)
        self.assertEqual(len(result['validation']),75)
        self.assertFalse(set(result['train']) & set(result['validation']))

    def test_align_exact_and_ambiguous(self):
        raw={(0,1):'Two  models.',(0,2):'A result.'}
        self.assertEqual(align_evidence(['Two models.'],raw),[(0,1)])
        raw[(0,3)]='Two models.'
        self.assertEqual(align_evidence(['Two models.'],raw),[(0,3)])
        self.assertIsNone(align_evidence(['Two   models.'],raw))
        self.assertIsNone(align_evidence(['FLOAT SELECTED'],raw))

    def test_supported_answers_and_real_unanswerables(self):
        rows,stats=prepare_paper(paper(),{})
        self.assertEqual(rows,prepare_paper(paper(),{})[0])
        self.assertEqual(stats['included_questions'],2)
        self.assertEqual(stats['excluded_missing_or_unresolved_text_support'],2)
        self.assertEqual(stats['excluded_mixed_answerability'],1)
        gold=[r for r in rows if r['question_id']=='q1']
        self.assertEqual({r['variant'] for r in gold},{'gold_clean','gold_with_distractors'})
        for r in gold:
            self.assertEqual(r['answer'],'20 samples')
            self.assertEqual(sum(c['kind']=='gold' for c in r['chunks']),1)
            msg=direct_messages(r['question'],r['chunks'],'type_aware')
            self.assertNotIn('gold_clean',str(msg))
            self.assertNotIn('paragraph_id',str(msg))
        self.assertTrue(all(r['answer']=='Unanswerable' for r in rows if r['question_id']=='q2'))

    def test_mined_source_validation_and_positive_exclusion(self):
        p=paper(); corpus=build_corpus([p],limit=1)
        c=next(c for c in corpus['chunks'] if c['text']=='The baseline uses 10 samples.')
        mined={('p','q1'):[dict(c,question=p['qas'][0]['question'],label=0,kind='hard_negative')]}
        rows,_=prepare_paper(p,mined)
        noisy=next(r for r in rows if r['variant']=='gold_with_distractors')
        self.assertTrue(any(x['kind']=='mined_distractor' for x in noisy['chunks']))
        self.assertEqual(len({x['paragraph_id'] for x in noisy['chunks']}),len(noisy['chunks']))
        mined[('p','q1')][0]['text']='bad text'
        with self.assertRaises(ValueError):
            prepare_paper(p,mined)

    def test_context_budget_never_truncates_gold(self):
        rows,stats=prepare_paper(paper(),{},max_chars=5)
        self.assertGreater(stats['excluded_context_budget'],0)
        self.assertFalse(any(r['question_id']=='q1' for r in rows))

    def test_dataset_writer_smoke_and_manifest(self):
        from scripts.prepare_scientific_reader_training import write_dataset
        ids=[str(i) for i in range(750)]
        source=[dict(paper(),id=pid) for pid in ids]
        manifest={'splits':{'train':ids,'validation':['eval'],'pilot':['pilot']},
                  'sha256':{}}
        with TemporaryDirectory() as d:
            root=Path(d)
            ranking=root/'ranking'
            ranking.mkdir()
            (ranking/'manifest.json').write_text('{}')
            (ranking/'train.jsonl').write_text('')
            with patch('scripts.prepare_scientific_reader_training.validate_ranking_manifest',return_value=manifest):
                result=write_dataset(source,ranking,root/'sft',max_papers=1)
            self.assertTrue(result['smoke_run'])
            self.assertEqual(len(result['selected']['train']),1)
            for group in ('train','validation'):
                data=[json.loads(line) for line in (root/'sft'/f'{group}.jsonl').read_text().splitlines()]
                self.assertTrue(data)
                self.assertEqual({r['paper_id'] for r in data},set(result['selected'][group]))
                for r in data:
                    self.assertEqual(r['messages'][-1],{'role':'assistant','content':r['answer']})
                    self.assertEqual(len(r['messages']),3)


if __name__=='__main__':
    unittest.main()
