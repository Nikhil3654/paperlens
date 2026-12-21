"""GPU-free regression tests for data and optimizer batch planning."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts import train_scientific_reader_gpu as reader


class TestScientificReaderGPU(unittest.TestCase):
    def test_batch_plan_uses_each_example_once_and_equal_rank_steps(self):
        rows = [(1024 if i % 2 else 2048, [1] * i, [2], i) for i in range(23)]
        plan = reader.plan_epoch(rows, 0)
        for world in (1, 2):
            actual = []
            for group in plan:
                for rank in range(world):
                    sub = list(reader.rank_microbatches(group, rank, world))
                    self.assertEqual(len(sub), reader.GLOBAL_BATCH // world)
                    actual.extend(row[-1] for row, w in sub if w)
            self.assertEqual(sorted(actual), list(range(23)))
        self.assertEqual(plan, reader.plan_epoch(rows, 0))

    def test_nested_zip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "renamed.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("folder/a", b"abc")
                z.writestr("folder/b", b"xyz")
            self.assertEqual(
                reader.bundle(temp, ["a", "b"]), {"a": b"abc", "b": b"xyz"}
            )

    def test_prompt(self):
        text = reader.prompt_text(
            [
                {"role": "system", "content": "instructions"},
                {"role": "user", "content": "question"},
            ]
        )
        self.assertTrue(text.endswith("<think>\n\n</think>\n\n"))
        self.assertNotIn("reference answer", text)
        with self.assertRaises(ValueError):
            reader.prompt_text([{"role": "assistant", "content": "reference answer"}])

    def test_paired_score(self):
        labels = [
            {
                "paper_id": "p",
                "question_id": "q",
                "references": [{"answer": "Yes", "type": "boolean"}],
            }
        ]
        a = {"q": {"answer": "No", "hit_token_limit": False}}
        b = {"q": {"answer": "Yes", "hit_token_limit": False}}
        _, sa = reader.score(a, labels)
        s, sb = reader.score(b, labels)
        self.assertEqual(s["answer_f1"], 100.0)
        self.assertEqual(reader.paired(sa, sb)["delta_pp"], 100.0)


if __name__ == "__main__":
    unittest.main()
