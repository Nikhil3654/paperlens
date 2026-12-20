import tempfile
from pathlib import Path
import unittest

from scripts.benchmark_scientific_answers_v2 import (
    CONFIGS, selected_chunks, score_record, load_predictions, evaluate, summarize_run,
)


def c(i,pid,text):
    return dict(chunk_id=i,paragraph_id=pid,original_paragraph=text,text=text)


class ScientificAnswersV2Tests(unittest.TestCase):
    def setUp(self):
        self.chunks=[c('a','p1','A'),c('b','p1','A'),c('c','p2','B')]
        self.pool=dict(chunks=self.chunks,orders={'dense':['a','b','c']})
        self.scores={'a':3,'b':2,'c':1}
        self.key=('paper','question')
        self.gold={self.key:dict(question='What?',answers={'answer':[
            dict(evidence=['B'],unanswerable=False,extractive_spans=['B'],
                 free_form_answer='',yes_no=None)]})}

    def test_fixed_vs_unique(self):
        fixed,_=selected_chunks(self.pool,('minilm','dense',3,'fixed',2),self.scores)
        unique,_=selected_chunks(self.pool,('minilm','dense',3,'unique',2),self.scores)
        self.assertEqual([x['paragraph_id'] for x in fixed],['p1'])
        self.assertEqual([x['paragraph_id'] for x in unique],['p1','p2'])

    def test_depth_is_applied_before_reranking(self):
        scores={'a':1,'b':2,'c':3}
        selected,_=selected_chunks(self.pool,('minilm','dense',2,'fixed',1),scores)
        self.assertEqual(selected[0]['chunk_id'],'b')

    def test_resume_and_scoring(self):
        contexts={self.key:{name:([self.chunks[-1]],self.chunks) for name in CONFIGS}}
        calls=[]
        def reader(question,chunks,name):
            calls.append(name)
            self.assertEqual(question,'What?')
            self.assertEqual(chunks,[self.chunks[-1]])
            return 'B'
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            rows=evaluate(self.gold,contexts,[self.key],folder,reader)
            self.assertEqual(len(rows),len(CONFIGS))
            self.assertEqual(len(calls),len(CONFIGS))
            # Simulate torn final line and resume without rerunning completed entries.
            with (folder/'predictions.jsonl').open('ab') as f:
                f.write(b'{"paper_id":')
            rows2=evaluate(self.gold,contexts,[self.key],folder,reader)
            self.assertEqual(rows,rows2)
            self.assertEqual(len(calls),len(CONFIGS))
            table,pairs,common=summarize_run(rows2,[self.key])
            self.assertEqual(table['baseline_top5']['answer_f1'],1)
            self.assertEqual(common['baseline_top10']['delta'],0)
            self.assertEqual(pairs['section40_top10']['reference'],'section40_top5')

if __name__=='__main__':
    unittest.main()
