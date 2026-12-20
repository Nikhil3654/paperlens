import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from src.scientific_neural_reader import messages_for
from src.scientific_reader_calibration import (
    CONTEXTS, STRATEGIES, direct_messages, question_hint, review_messages,
    needs_abstention_review, choose_review,
)
from scripts.benchmark_scientific_reader_calibration import evaluate, load_rows, summarize_run
from src.scientific_input_bundles import locate_bundle, safe_extract


class ReaderCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.key = ('paper','question')
        self.gold = {self.key:dict(question='How many examples?',
            answers={'answer':[dict(evidence=['There are 20 examples.'],
                   extractive_spans=['20'],free_form_answer='',yes_no=None,unanswerable=False)]})}
        self.chunks = [dict(chunk_id='chunk',paragraph_id='paragraph',text='There are 20 examples.',
                            original_paragraph='There are 20 examples.')]
        self.contexts = {self.key:{c:(self.chunks,self.chunks) for c in CONTEXTS}}

    def test_exact_original_prompt(self):
        self.assertEqual(direct_messages('Question?',self.chunks,'original'),
                         messages_for('Question?',self.chunks))

    def test_question_type_uses_text_only(self):
        self.assertIn('yes/no',question_hint('Does this work?'))
        self.assertIn('quantity',question_hint('How many examples?'))
        self.assertIn('fact',question_hint('Which model was used?'))
        self.assertIn('Candidate answer',review_messages('Q?',self.chunks,'draft')[1]['content'])

    def test_review_fallback(self):
        self.assertTrue(needs_abstention_review('Unanswerable.'))
        self.assertTrue(needs_abstention_review(''))
        self.assertFalse(needs_abstention_review('20'))
        self.assertEqual(choose_review('20',''),'20')

    def test_abstention_review_and_resume(self):
        calls = []
        def gen(messages):
            calls.append(messages)
            return '20' if 'Candidate answer' in messages[-1]['content'] else 'Unanswerable'
        with TemporaryDirectory() as d:
            path = Path(d)/'predictions.jsonl'
            rows = evaluate(self.gold,self.contexts,[self.key],path,gen)
            self.assertEqual(len(rows),len(CONTEXTS)*len(STRATEGIES))
            self.assertEqual(len(calls),10)
            for c in CONTEXTS:
                self.assertEqual(rows[(*self.key,c+'__abstention_review')]['predicted_answer'],'20')
                self.assertEqual(rows[(*self.key,c+'__abstention_review')]['generation_calls'],2)
            table,_,_,_ = summarize_run(rows,[self.key],draws=40)
            self.assertEqual(table[CONTEXTS[0]+'__type_aware']['false_abstentions'],1)
            self.assertEqual(table[CONTEXTS[0]+'__self_review']['answer_f1'],1)
            with path.open('ab') as f:
                f.write(b'{"partial":')
            self.assertEqual(len(evaluate(self.gold,self.contexts,[self.key],path,gen)),12)
            self.assertEqual(len(calls),10)

    def test_review_only_when_needed(self):
        def gen(messages):
            return 'Unanswerable' if 'Candidate answer' in messages[-1]['content'] else '20'
        with TemporaryDirectory() as d:
            rows = evaluate(self.gold,self.contexts,[self.key],Path(d)/'p.jsonl',gen)
            for c in CONTEXTS:
                r = rows[(*self.key,c+'__abstention_review')]
                self.assertEqual(r['predicted_answer'],'20')
                self.assertEqual(r['generation_calls'],1)
                self.assertIsNone(r['review_answer'])

    def test_tampered_record_rejected(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'p.jsonl'
            evaluate(self.gold,self.contexts,[self.key],p,lambda _: '20')
            lines = p.read_text().splitlines()
            r = json.loads(lines[0]); r['answer_f1'] = 0
            lines[0] = json.dumps(r)
            p.write_text('\n'.join(lines)+'\n')
            with self.assertRaises(ValueError):
                load_rows(p,self.gold,self.contexts,{self.key})


class InputBundleTests(unittest.TestCase):
    def test_zip_nested_and_renamed(self):
        with TemporaryDirectory() as d:
            root = Path(d); input_ = root/'input'; input_.mkdir()
            path = input_/'renamed.ZIP'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('./nested/candidate.json','{}')
                z.writestr('./nested/scores/model.json','{}')
            found = locate_bundle(('candidate.json','scores/model.json'),[input_],
                                  root/'cache','test')
            self.assertEqual((found/'candidate.json').read_text(),'{}')

    def test_duplicate_identical_and_partial(self):
        with TemporaryDirectory() as d:
            root = Path(d); a=root/'a'; b=root/'b'
            for p in (a,b):
                p.mkdir()
                (p/'a.json').write_text('{}')
                (p/'b.json').write_text('1')
            self.assertIn(locate_bundle(('a.json','b.json'),[root],root/'cache','test'),(a,b))
            (b/'b.json').write_text('2')
            with self.assertRaises(ValueError):
                locate_bundle(('a.json','b.json'),[root],root/'cache','test')
            with self.assertRaises(FileNotFoundError):
                locate_bundle(('a.json','missing.json'),[root],root/'cache','test')

    def test_unsafe_archive(self):
        with TemporaryDirectory() as d:
            root=Path(d); path=root/'bad.zip'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('../evil','bad')
            with self.assertRaises(ValueError):
                safe_extract(path,root/'target')


if __name__ == '__main__':
    unittest.main()
