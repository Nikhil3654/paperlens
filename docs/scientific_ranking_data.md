# Scientific reranker: training data

This additive experiment does not alter the PDF library, QASPER pilot, web API,
or the frozen SciFact verifier. It uses the pinned QASPER training revision and
BGE-small checkpoint from the reproduced Kaggle control. The original sorted
50-paper corpus must match the historical SHA-256 before proceeding.

## Data split and supervision

- 50 original pilot papers are excluded from both training and checkpoint selection.
- The remaining 838 training papers are deterministically ordered by SHA-256 of
  `42:<paper ID>`; 88 are allocated to internal validation and 750 to training.
- Official validation and test are never downloaded by this command.
- Existing 220-word chunks with 40-word overlap and normalized BGE embeddings
  are retained. Query instruction is disabled, matching the control.
- For each training question, all annotators' text evidence is mapped to its
  original paper. Exact matches are accepted; normalized whitespace matches are
  accepted only if unique. Unresolved/ambiguous text evidence excludes the
  question from training. Figure/table markers are excluded by the existing
  text-only evaluator. Questions without textual positives are not used as
  negative-only training examples.
- Each positive paragraph contributes its highest-ranked chunk. These are weak
  labels: a selected chunk need not contain all evidence in its paragraph.
- Up to four hard negatives are selected from the 20 highest-ranked chunks,
  with at most one chunk per paragraph. Up to two further negatives are sampled
  deterministically from remaining unannotated paragraphs. Known positive and
  normalized-equivalent paragraphs cannot become negatives. Unannotated does
  not imply irrelevant, so false negatives remain possible.
- Internal validation stores the same retriever's top 20 chunks and original
  exact-text references for later checkpoint selection, without injecting gold
  evidence into the candidate list. No training normalization changes the
  existing validation scoring formula.

## Run

Install the existing QASPER requirements, sentence-transformers and faiss-cpu.

```bash
python -m pytest tests/test_scientific_ranking_data.py tests/test_qasper_evaluation.py -q
python -m scripts.prepare_scientific_ranking --device cuda --max-train-papers 20 --max-validation-papers 5 --output data/qasper/ranking_smoke
python -m scripts.prepare_scientific_ranking --device cuda --output data/qasper/scientific_ranking
```

The smoke run is not a full training dataset. Output folders must not exist yet;
use a new folder for another run. Each output contains `train.jsonl`,
`validation.jsonl` and `manifest.json` with data/model revisions, paper IDs,
counts, seeds and SHA-256 checksums. Keep generated data local or private; don't
commit generated question/passage data or model weights to Git. The next step
is a training runner that verifies this manifest, selects checkpoints using
internal validation Evidence F1@3, and evaluates the frozen selected checkpoint
on the official held-out validation split. No model has been trained by this
script. GPU timing and real-data counts must be measured by running it.
