# SciFact end-to-end evaluation — training stage

This milestone evaluates an existing **complete 809-claim training run**. It does not
re-run model inference, change the retrieval model, or read gold evidence during
prediction generation. The gold labels are read only by the evaluation step.

## Why official evaluation?

The original component experiments measured retrieval or claim–document verdict
quality with gold abstracts. The integrated pipeline retrieves documents, predicts
verdicts and selects citation sentences **without being given gold evidence**.

We therefore use the official AI2 SciFact evaluator, without editing its scoring
logic: <https://github.com/allenai/scifact-evaluator>. It reports:

- `abstract_label_only_f1`: relevant document and correct verdict.
- `abstract_rationalized_f1`: correct document/verdict and a complete annotated
  rationale among the first three supplied sentences (or a longer minimum rationale).
- `sentence_selection_f1`: rationale selection without requiring the verdict label.
- `sentence_label_f1`: rationale sentence selection *and* correct verdict.

These are benchmark-specific micro-F1 scores, not accuracy on arbitrary PDFs.
An evidence-free gold entry **does not prove** there is no scientific evidence.

## Kaggle: score the existing run (no GPU needed)

1. Commit and push `scripts/evaluate_pipeline.py`, `tests/test_evaluate_pipeline.py`
   and this document on the **existing** `verification` branch.
2. Checkout that new SHA in the *same* Kaggle session that contains
   `/kaggle/working/reports/pipeline_train/{summary.json,predictions.jsonl,results.jsonl}`.
   If the Kaggle session was restarted, reattach those three files before scoring.
3. Clone the independent upstream evaluator into `/kaggle/working/scifact-evaluator`:

   ```python
   import subprocess
   from pathlib import Path

   evaluator_repo = Path('/kaggle/working/scifact-evaluator')
   if not evaluator_repo.exists():
       subprocess.run(['git', 'clone', 'https://github.com/allenai/scifact-evaluator.git',
                       str(evaluator_repo)], check=True)
   print(subprocess.check_output(['git', '-C', str(evaluator_repo),
                                  'rev-parse', 'HEAD'], text=True).strip())
   ```

   Save that evaluator commit SHA; it is also recorded in the generated report.

4. Run the wrapper from the PaperLens working directory:

   ```python
   import subprocess, sys
   from pathlib import Path

   project = Path('/kaggle/working/paperlens')
   cmd = [
       sys.executable, '-m', 'scripts.evaluate_pipeline',
       '--data', str(project / 'data/scifact'),
       '--predictions', '/kaggle/working/reports/pipeline_train/predictions.jsonl',
       '--evaluator', '/kaggle/working/scifact-evaluator/evaluator/eval.py',
       '--output', '/kaggle/working/reports/pipeline_evaluation',
       '--compare-top1',
   ]
   subprocess.run(cmd, cwd=project, check=True)
   ```

   The tool requires the full run's `summary.json` and verifies its dataset hashes,
   split, count, and `partial_run=False`. It rejects missing, duplicate and
   out-of-order claim IDs; invalid labels/doc IDs; and invalid sentence offsets.

5. Archive `/kaggle/working/reports/pipeline_evaluation`. Keep the original
   pipeline `summary.json`, `predictions.jsonl`, and `results.jsonl` separately:

   ```python
   import shutil
   shutil.make_archive('/kaggle/working/pipeline_evaluation', 'zip',
                       '/kaggle/working/reports/pipeline_evaluation')
   ```

## Files and interpretation

| File | Meaning |
|---|---|
| `official_full.json` | Unmodified official evaluator output for top-three-document pipeline. |
| `official_top1.json` | Official score when **only the rank-one positive source** is kept. |
| `top1_predictions.jsonl` | Reproducible post-hoc ablation of the same model run. |
| `per_claim_audit.csv` | Counts of gold/predicted documents, matches, and misses; helps locate failures. |
| `summary.json` | Official metrics, source hashes, model config and evaluator provenance. |

The top-one comparison is **not** a separately timed model experiment: all model
predictions came from the same original top-three run. It measures the impact of
keeping extra sources. When assessing inference speed or memory, run each actual
configuration independently later.

Some gold claims lack evidence annotations. Extra model predictions on those
claims are *unannotated according to the benchmark*, not automatically false.
The main primary metric for the next engineering decision is official
`abstract_rationalized_f1`; consider `sentence_label_f1` alongside it.

Do not evaluate or tune on the 300-claim dev split yet. First review the full
training run, choose the next single change, freeze it, and then evaluate dev.
