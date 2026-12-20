# Scientific Answering V2

## Retrieval result and decision

The completed Scientific Retrieval V2 archive contains 180 configurations
and 45,540 question/configuration records on 253 questions from 88 internal
development papers. Replaying the original dense top-20 and top-40 pools
matched every candidate order, and historical fixed top-k text Evidence F1
matched exactly.

At candidate depth 40, section-aware retrieval achieved 95.45% text-gold
hit rate. MiniLM fixed top-5 on those candidates achieved 75.76%, compared
with 71.72% on the original raw-dense depth-20 pool. Its 26.90% text-gold
Evidence F1 is +1.33 percentage points over the original 25.57% (exploratory
95% paired paper-cluster bootstrap interval −0.38 to +3.07 pp).

Qwen3-Reranker-4B at raw-dense depth 80 with ten unique passages achieved
86.87% text-gold hit rate and 76.20% text-gold recall; its text-gold F1 was
18.85%. This illustrates the tradeoff between additional context and evidence
precision. We will test whether answers improve before changing training.

## Frozen reader experiment

All seven configurations use Qwen3-14B, revision
40c069824f4251a91eefaf281ebe4c544efd3e18, 4-bit NF4, the original prompt,
greedy decoding, 256 output tokens, and no thinking. They differ only by
retrieval context. The reader is freshly run for the original baseline too,
to control potential runtime drift from the previous 29.62% Answer F1.

| Configuration | Purpose |
|---|---|
| baseline_top5 | original MiniLM raw dense depth 20 and top 5 |
| baseline_top10 | same retriever/reranker; test context budget |
| section40_top5 | leading fixed top-5 retrieval configuration |
| section40_top10 | matched section-aware budget comparison |
| hybrid20_top10 | efficient high-coverage MiniLM configuration |
| qwen4b80_top5 | alternative reranker at fixed top-5 |
| qwen4b80_unique10 | strongest observed hit rate, ten unique paragraphs |

Select chunks using saved scores and source text, reproducing the stored
retrieval metrics and exact original reader baseline chunks. No gold text or
reference answers are supplied to inference.

Run notebooks/PaperLens_Scientific_Answering_V2.ipynb on Kaggle (GPU, internet,
private), attaching the ranking dataset, original answer benchmark inputs
and completed V2 retrieval results. No reranker checkpoints are required.
The smoke run uses five questions and has a separate output path. Full
results have 1,771 answers; incomplete runs can resume with the same frozen
inputs, implementation and reader metadata. Export the result archive.

Report Answer F1, exact match, selected evidence F1, text-gold recall/hit,
answerability, abstention, inference latency and context size. Compute paired
paper-cluster bootstrap intervals (4,000 draws) against the fresh baseline
and matched comparisons. The configuration choices and intervals are
exploratory because upstream models/configurations were selected using
these internal development papers.

Do not claim that this is an official QASPER benchmark or that an external
benchmark has been beaten. Next, choose training improvements based on
reader/evidence failure analysis and eventually evaluate once on held-out
papers.
