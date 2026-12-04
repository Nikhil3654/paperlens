# QASPER evidence-retrieval evaluation (50-paper TRAIN pilot)

This evaluates **retrieval**, not answer generation. **Never report the numbers as
held-out, official test-set performance or Answer F1.** The index comes from QASPER
training-paper abstracts and paragraphs only; question and gold-answer annotations
are fetched separately and consulted **only after retrieval**.

## Requirements

1. Finish the `application` branch QASPER pilot: `python -m scripts.qasper_pilot import --limit 50` and `python -m scripts.qasper_pilot build`.
2. Use the same `.venv` and install `requirements-qasper.txt`.
3. Leave the QASPER pilot index and corpus unmodified while comparing methods.

## Run (PowerShell)

```powershell
cd D:\paperlens1\paperlens
.\.venv\Scripts\python.exe -m pytest tests/test_qasper_evaluation.py -v
.\.venv\Scripts\python.exe -m scripts.evaluate_qasper --mode both --k 1 3 5 --max-questions 30
```

For all questions in the pilot's 50 training papers (after checking the smaller run):

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_qasper --mode both --k 1 3 5 --max-questions 0
```

The script downloads the **same pinned training revision** recorded in the
pilot manifest, unless `--source original_rows.json` supplies an existing copy
of the original **annotated** rows. A corpus created from `--source` needs its
matching original file for scoring. The script rejects a source whose paragraph
text disagrees with the indexed corpus.

Results are saved locally to `data/qasper/pilot/evaluation/metrics.json` and
`per_question.jsonl`, underneath the already ignored `data/qasper/` directory.
Do not commit downloaded dataset content, embeddings, gold answers, or local reports.

## Scoring and caveats

- **Paper-scoped** retrieval: each question searches only the paper it belongs
  to, consistent with the official QASPER reading task; this is **not** an
  all-library retrieval measurement.
- **Evidence F1@k**: deduplicate predicted paragraphs from the top-k **chunks**;
  compare the **exact original paragraph strings** with the annotation evidence;
  evaluate each annotation separately and take the maximum. The paragraph F1
  computation matches the official QASPER evaluator's `paragraph_f1_score`.
  The `--text_evidence_only` convention excludes `FLOAT SELECTED` table/figure
  evidence; no-text-evidence questions stay in the macro F1 denominator.
- **Text-evidence Recall@k / Hit@k**: descriptive additions, averaged only over
  questions having at least one nonempty textual gold evidence annotation.
- The gold source may contain some unmatchable paragraph strings, which the
  report counts. Do not silently discard these from the evidence F1 calculation.
- `k` counts retrieved **chunks**, which may refer to the same paragraph.
  Because the paper has multiple chunks per paragraph, the score may be below
  a true top-k *paragraph* retriever. Always report this distinction.
- All metrics are training-pilot diagnostics. The 50-paper subset is selected
  deterministically by paper ID; `--max-questions` samples questions in a deterministic round-robin across
  paper IDs, sorted by question ID within each paper (not a random sample).
- The optional `--rerank` toggle adds the existing MiniLM reranker; its model
  load cost and warm inference times should be reported separately.
- We do **not** output Answer F1: the current QASPER feature is retrieval-only.
  Official full QASPER scores require a held-out development/test run and
  actual answer predictions evaluated with the official evaluator.

References:
- Official scorer: https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py
- Official dataset: https://huggingface.co/datasets/allenai/qasper

## Next engineering decisions

Compare semantic and hybrid Evidence F1 and Recall@5 on identical questions.
Inspect low-scoring cases and annotation mapping coverage before changing
chunk sizes or ranking weights. Freeze a configuration before running a
**separate development-split** evaluation, then scale the collection.
