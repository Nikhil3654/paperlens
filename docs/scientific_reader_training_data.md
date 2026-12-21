# Scientific reader supervised training data

## Prior result

The completed reader calibration console output reports 3,036 predictions on the
same internal 253 questions. Qwen4B unique top-10 with conditional abstention
review achieved 37.63% Answer F1 versus 31.12% with the original prompt
(+6.51 pp; reported exploratory paired interval +2.65 to +10.52 pp).
Type-aware prompting reached 36.23% in one call. The best strategy reduced
false abstentions from 44 to 12 but missed 22 of 29 truly unanswerable questions.
The saved aggregate JSON is transcribed from the console output; raw predictions
were lost when the Kaggle kernel reset. This is not an independently replayed
benchmark. Do not rerun it solely to recover this result while GPU budget is low.

## Data design

Use the exact pinned QASPER train revision and verify the existing ranking
manifest and both dataset checksums. Retrieve only the official train partition.
Split the 750 existing ranking-training papers into 675 reader fit papers and
75 reader checkpoint-selection papers by deterministic hash. The 88 internal
evaluation papers, 50 pilot papers and official validation/test partitions
remain excluded. Both new splits are paper-disjoint.

For each question select the first usable individual human reference. Skip
mixed answerability, contradictory boolean answers, figure/table evidence,
ambiguous or unresolved text, and extractive spans absent from the aligned
paragraphs. Keep all aligned complete textual paragraphs; do not truncate gold.
Create a clean example and, where feasible, a shuffled noisy example with up
to ten unique paragraphs. Prefer source-validated hard-negative chunks from
the existing training-only ranking data, then lexical same-paper distractors.
Unannotated distractors can be relevant; gold evidence remains available.
Unanswerable examples require unanimous human unanswerability and use
five- and ten-passage contexts when available. No synthetic negative examples
are labelled unanswerable. Keep the selection metadata outside prompts.

Use the type-aware prompt with question text only for conditioning, plus the
source passage text and the annotated target as a separate assistant message.
The character limit is 14,000 for context; exact token lengths, answer-only
loss masking and truncation/skip policy must be measured before QLoRA.
Checkpoint selection uses the inner reader validation split; the 88-paper
benchmark remains for post-training development comparison.

## Run on CPU

Attach the private scientific-ranking-dataset ZIP to the notebook. Internet
is needed to fetch the pinned QASPER training source. No model or GPU is
loaded. The five-paper-per-split smoke run is separate from full preparation.
The full dataset is exported as scientific_reader_training_dataset.zip
with train.jsonl, validation.jsonl, manifest.json and checksums. Keep data
and future adapters private. Commit code, notebook, docs and aggregate metrics
only. Actual example counts require a dataset run. Then train with completion
masking and a fixed zero-shot comparison on the same reader architecture.

If Kaggle GPU capacity is exhausted, this stage can be run locally or on
a CPU notebook with appropriate internet access. Use GPU training later
within the available service quota.
