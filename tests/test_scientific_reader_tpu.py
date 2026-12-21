"""CPU-only regression tests for the standalone TPU reader."""

import tempfile
import unittest
import zipfile
from pathlib import Path

try:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scripts import train_scientific_reader_tpu as r
except ImportError:
    r = None


@unittest.skipIf(r is None, "Optional JAX reader dependencies unavailable")
class TestScientificReaderTPU(unittest.TestCase):
    def tiny(self):
        cfg = dict(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        rng = np.random.default_rng(100)

        def w(*shape):
            return rng.normal(0, 0.1, shape).astype(np.float32)

        def ones(*shape):
            return np.ones(shape, np.float32)

        base = dict(
            embed=w(128, 32),
            norm=ones(32),
            layers=dict(
                q=w(2, 32, 32),
                v=w(2, 16, 32),
                k=w(2, 16, 32),
                o=w(2, 32, 32),
                gate=w(2, 64, 32),
                up=w(2, 64, 32),
                down=w(2, 32, 64),
                qn=ones(2, 8),
                kn=ones(2, 8),
                pre=ones(2, 32),
                mid=ones(2, 32),
            ),
        )
        return base, r.init_lora(cfg)

    def test_wrapped_archive_and_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "anything.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("wrapper/a.jsonl", b"example")
                z.writestr("wrapper/b.jsonl", b"reference")
            self.assertEqual(
                r.bundle(temp, ("a.jsonl", "b.jsonl"))["a.jsonl"], b"example"
            )
        prompt = r.prompt_text(
            [
                {"role": "system", "content": "instructions"},
                {"role": "user", "content": "question"},
            ]
        )
        self.assertTrue(prompt.endswith("<think>\n\n</think>\n\n"))
        self.assertNotIn("reference", prompt)

    def test_masked_loss_and_sharded_update(self):
        base, a = self.tiny()
        rep, shard, update, evaluate, _ = r.distributed(jax.local_devices())
        n = len(jax.local_devices())
        base = jax.device_put(base, rep)
        # Two response tokens and one masked label per row.
        batch = (
            np.tile(np.array([1, 2, 3, 4, 5, 0], np.int32), (n, 1)),
            np.full(n, 3, np.int32),
            np.tile(np.array([4, 5, 0], np.int32), (n, 1)),
            np.full(n, 2, np.int32),
        )
        a = jax.device_put(a, rep)
        before = evaluate(base, a, jax.device_put(batch, shard))
        altered = batch[2].copy()
        altered[:, -1] = 11
        after = evaluate(
            base, a, jax.device_put((batch[0], batch[1], altered, batch[3]), shard)
        )
        np.testing.assert_allclose(before, after, rtol=1e-6)
        z = jax.tree.map(jnp.zeros_like, a)
        state, loss, grad = update(
            base, (a, z, z), jax.device_put(batch, shard), np.float32(1e-3), np.int32(1)
        )
        self.assertTrue(np.isfinite(loss) and float(grad) > 0)
        self.assertGreater(np.max(np.abs(np.asarray(state[0]["qb"]))), 0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            r.checkpoint(path, state, state[0], {"signature": {"test": 1}, "step": 1})
            loaded, best, meta = r.restore(
                path / "reader_checkpoint.npz", a, {"test": 1}
            )
            np.testing.assert_array_equal(best["qb"], state[0]["qb"])
            np.testing.assert_array_equal(loaded[1]["qb"], state[1]["qb"])
            self.assertEqual(meta["step"], 1)

    def test_cache_and_greedy_decode(self):
        base, a = self.tiny()
        base, a = jax.tree.map(jnp.asarray, (base, a))
        ids = jnp.array([[2, 3, 4, 5, 0, 0], [6, 7, 8, 9, 10, 11]], dtype=jnp.int32)
        got = np.asarray(
            jax.jit(
                lambda b, a, x, l: r.generate(b, a, x, l, limit=5, eos=1000, pad=1001)
            )(base, a, ids, jnp.array([4, 6]))
        )
        for i, length in enumerate([4, 6]):
            tokens = list(np.asarray(ids[i, :length]))
            expected = []
            for _ in range(5):
                h, _ = r.forward(
                    base, a, jnp.array([tokens]), jnp.arange(len(tokens))[None, :]
                )
                t = int(jnp.argmax(h[0, -1] @ base["embed"].T))
                tokens.append(t)
                expected.append(t)
            np.testing.assert_array_equal(got[i], expected)

    def test_score_and_paired_papers(self):
        ref = [
            {
                "paper_id": "p",
                "question_id": "q",
                "references": [{"answer": "a method", "type": "extractive"}],
            },
            {
                "paper_id": "p",
                "question_id": "r",
                "references": [{"answer": "Unanswerable", "type": "none"}],
            },
        ]
        before, a = r.score(
            {
                "q": {"answer": "Unanswerable", "hit_token_limit": False},
                "r": {"answer": "No", "hit_token_limit": False},
            },
            ref,
        )
        after, b = r.score(
            {
                "q": {"answer": "method", "hit_token_limit": False},
                "r": {"answer": "Unanswerable", "hit_token_limit": False},
            },
            ref,
        )
        self.assertEqual(before["false_abstentions"], 1)
        self.assertEqual(before["missed_abstentions"], 1)
        self.assertEqual(after["answer_f1"], 100.0)
        self.assertEqual(r.paired(a, b)["delta_pp"], 100.0)


if __name__ == "__main__":
    unittest.main()
