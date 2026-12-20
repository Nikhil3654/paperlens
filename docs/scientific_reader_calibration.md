# Scientific reader calibration

## Motivation

On the frozen internal development split, the best Answering V2 configuration
achieved 31.12% Answer F1, compared with 29.62% for the original top-5 context.
The paired interval includes zero. Of 135 questions with complete text-reference
coverage, 29 received zero Answer F1 and 21 of those were answered Unanswerable.
The generated extractive and abstractive answers were commonly longer than the
human references. These observations motivate a controlled prompt experiment.

## Fixed experimental conditions

Use Qwen3-14B at the previous revision
40c069824f4251a91eefaf281ebe4c544efd3e18, 4-bit NF4, greedy decoding, disabled
thinking and 256 output tokens. Instructions are changed while the question text,
retrieved chunk text, context order, model weights and evaluator remain fixed.

Use two frozen contexts selected from Answering V2:

- Section-aware dense at depth 40, MiniLM-L12 and fixed top-5 (29.82% Answer F1).
- Raw dense at depth 80, Qwen3-Reranker-4B and unique top-10 (31.12% Answer F1).

For each context evaluate:

| Strategy | Procedure |
|---|---|
| original | Historical prompt, rerun fresh |
| concise | Short factual answer with exact quantities and no filler |
| type_aware | Concise prompt and question-wording hints for boolean/quantity questions |
| extractive_first | Prefer exact spans and permit supported synthesis |
| self_review | Generate type-aware draft, then review/correct it with the same model |
| abstention_review | Review a type-aware draft only when it abstains or is empty |

Both review strategies use the same draft and, when applicable, same review
generation. Invalid empty review outputs preserve the draft; invalid empty
direct outputs remain empty predictions. Conditional review costs reflect its
own deployment calls. Same-model review is not independently validated citation
entailment or probabilistic calibration. No reference answer or evidence
annotation is passed to the model. Reference types are fixed from annotations
only during scoring.

The full experiment contains 253 questions and 12 configurations (3,036
predictions, 2,530 actual model generation calls ignoring resumed rows and
separate smoke tests). Every strategy is compared with its own fresh original
prompt under matched evidence, and with the previous best context's fresh
original prompt. Paired paper-cluster bootstrap intervals use 4,000 draws.
Measure Answer F1, exact match, answerability accuracy, false/missed abstentions,
answer lengths, complete-reference-coverage failures, empty predictions, and
generation cost. Results are exploratory and intervals are not adjusted for
multiple comparisons. Do not use these internal papers as an official test.

## Run

Use notebooks/PaperLens_Scientific_Reader_Calibration.ipynb with private Kaggle
inputs (ranking dataset, original evidence/annotations, Retrieval V2 results).
Enable GPU and internet. No reranker weights are needed. Run the separate
five-question smoke test and full evaluation. The notebook validates bundle
contents before loading the reader, accepts ZIP archives or extracted folders,
and saves a partial ZIP every 25 questions. Resume with the same code, inputs,
model and reader runtime. Send the completed
scientific_reader_calibration_results.zip for analysis.

## Next

Use the results to decide the training prompt and prepare QASPER supervised
fine-tuning data using only the 750 designated training papers. Keep the 88
internal evaluation papers, 50 pilot papers and official validation/test
partitions out of training. Compare matched pretrained versus fine-tuned
readers and eventually perform an official held-out evaluation.
