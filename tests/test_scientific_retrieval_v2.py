import json
from pathlib import Path
import tempfile
import unittest

from src.scientific_retrieval_v2 import (
    bm25_orders, build_paper_pools, metrics_for, ordered_ids, rrf, score_pool,
)
from scripts.benchmark_scientific_retrieval_v2 import append_row, read_rows, lock


def chunk(cid, pid, text, section):
    return dict(chunk_id=cid, paragraph_id=pid, paper_id='paper', text=text,
                original_paragraph=text if pid != 'a' else 'the full paragraph',
                section_name=section)


class RetrievalV2Tests(unittest.TestCase):
    def setUp(self):
        self.chunks = [chunk('a1','a','model','Methods'),
                       chunk('a2','a','method detail','Methods'),
                       chunk('b1','b','accuracy 95%','Results')]
        self.question = dict(question_id='q', paper_id='paper', question='accuracy',
                             evidence=[['accuracy 95%']])
        self.row = dict(question_id='q', paper_id='paper', question='accuracy',
                        chunks=self.chunks, orders={'dense':['a1','a2','b1'],
                        'section_dense':['b1','a2','a1'], 'hybrid':['b1','a1','a2']})

    def test_sparse_and_fusion(self):
        self.assertEqual(bm25_orders(['accuracy'], self.chunks)[0][0], 'b1')
        self.assertEqual(rrf(['a','b'], ['b','a']), ['a','b'])
        with self.assertRaises(ValueError):
            rrf(['a','b'], ['a','c'])

    def test_no_gold_in_retrieval(self):
        def rank(questions, chunks):
            self.assertEqual(questions, ['accuracy'])
            self.assertTrue(all('original_paragraph' not in c and 'evidence' not in c for c in chunks))
            return [chunks]
        row = build_paper_pools('paper', self.chunks, [self.question], rank)[0]
        self.assertNotIn('evidence', row)
        self.assertEqual(set(row['orders']['hybrid']), {'a1','a2','b1'})

    def test_union_scored_once_and_depth(self):
        calls = []
        def predict(pairs):
            calls.extend(pairs)
            return [float('accuracy' in p) for q,p in pairs]
        scores = score_pool(self.row, ('dense','hybrid'), predict, depth=3)
        self.assertEqual(len(calls),3)
        self.assertEqual(ordered_ids(self.row,'dense',2,scores), ['a1','a2'])
        self.assertEqual(ordered_ids(self.row,'dense',3,scores)[0], 'b1')

    def test_dedup_and_exact_text_metrics(self):
        fixed = metrics_for(self.row, self.row['orders']['dense'], self.question['evidence'], 2)
        unique = metrics_for(self.row, self.row['orders']['dense'], self.question['evidence'], 2, True)
        self.assertEqual(fixed['count'],1)
        self.assertEqual(fixed['recall'],0)
        self.assertEqual(unique['count'],2)
        self.assertEqual(unique['recall'],1)

    def test_resume_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'scores.jsonl'
            append_row(path, {'question_id':'a','scores':{}})
            with path.open('ab') as f:
                f.write(b'{"question_id":')
            self.assertEqual(set(read_rows(path)), {'a'})
            append_row(path, {'question_id':'b','scores':{}})
            self.assertEqual(set(read_rows(path, repair=False)), {'a','b'})
            cfg = Path(d)/'config.json'
            lock(cfg, {'revision':'one'})
            lock(cfg, {'revision':'one'})
            with self.assertRaises(ValueError):
                lock(cfg, {'revision':'two'})


if __name__ == '__main__':
    unittest.main()
