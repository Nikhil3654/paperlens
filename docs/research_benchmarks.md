# Scientific answering benchmark

Start from the frozen scientific-ranking retrieval results and answer annotations.
The benchmark replays all 253 questions on 88 internal train-split development papers.
It is not an official held-out evaluation. Gold labels never enter the normal reader
prompt. The explicitly named gold_text control intentionally uses annotated text.
No-evidence controls use no context (the rule reader always abstains).

Answer F1 follows the original QASPER normalization and maximum over annotators:
https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py.
Full Evidence F1 and text-only Evidence F1 are reported separately; they are selector
metrics, not reader-generated or verified citations. The rule writer's text-only mode
removes generated citation labels and preserves its gate and four-chunk limit.
Gold text chooses the first nonempty textual reference in dataset order; it is a
reader diagnostic, not a strict upper bound. Exact-match and answerability accuracy
are additional metrics, not official QASPER results. Invalid neural answers score zero.
The per-type F1 grouping follows the official best-reference tie convention.

Published research targets (not achieved or comparable to internal dev scores):
- QASPER, NAACL 2021: https://arxiv.org/abs/2105.03011
- D3 discourse-aware retrieval: https://arxiv.org/abs/2311.13565
- DISRetrieval: https://arxiv.org/abs/2506.06313

Development goals: 40+ full Evidence F1 and Answer F1 on the frozen official test
protocol, then target 50+ on both. Confirm evaluation settings with each paper.
Do not select architectures, prompts, or thresholds using official test scores.

Run `python -m scripts.benchmark_scientific_answers --help` for flags. CPU rule runs
all six configurations by default. Neural runs use pinned Hugging Face revisions,
4-bit NF4 with FP16 compute by default, deterministic greedy decoding, and no silent
input truncation. Neural inference is untested on Kaggle in this patch. Start with
`--limit 5` in a separate output directory, then run all questions without `--limit`.
Use `--resume` with identical arguments, inputs, code, dependencies and hardware
if interrupted. Preserve run directories between Kaggle sessions; do not commit
predictions, annotations or model weights. Results include per-question outputs,
paired paper-cluster bootstrap intervals, input fingerprints and model metadata.
The reported latency excludes model loading and retrieval; it is reader latency.

For later training: build supervised QA examples on training papers only, mix
reference-evidence and retrieved/hard-negative contexts, then compare QLoRA 8B/14B
with full checkpoint selection on development. Do not train on the 88 validation
papers or official dev/test. Establish reader and retrieval baselines before training.
