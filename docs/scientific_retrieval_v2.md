# Scientific retrieval V2

## Motivation and scope

The frozen Qwen3-14B benchmark on 253 internal development questions (88 papers)
achieved 29.620% Answer F1 with fixed top-5 evidence, vs 28.552% with the
out-of-fold adaptive policy and 42.878% with gold text. Gold text is a diagnostic
input, not a strict theoretical ceiling. Do not treat this split as a held-out
QASPER test.

The previous fixed top-5 system hit an annotated text paragraph for 142 of 198
text-gold questions; there were 28 selection misses, 16 cases with gold only in
the deeper pool and 12 with no gold in the top 40. This motivates deeper
candidate pools and improved ranking before further reader training.

## Experiment matrix

- Raw BGE-small (frozen revision) vs section-enriched BGE-small vs section BGE +
  section BM25 (RRF constant 60). Candidate metrics at depth 20, 40, 80, full.
- Frozen epoch-4 trained MiniLM-L12 BCE reranks all three methods at each depth,
  including full-paper depth. Candidate scores are computed once per question.
- BGE-reranker-v2-m3 (FP16) and Qwen3-Reranker-4B/8B (4-bit NF4) rerank matching
  raw-dense prefixes at depths 20, 40, 80. No fine-tuning is done in this step.
- Fixed top-k chunks followed by paragraph deduplication, versus unique
  top-k paragraphs (k = 1, 3, 5, 10). Compare matching policies and budgets.

Full-paper candidate coverage diagnoses source limitations; it is not an
end-to-end quality score. Report all-question Evidence F1, text-gold Evidence F1,
text-gold recall and hit rate, and mean number of returned paragraphs. Keep the
full Qwen answer benchmark frozen until selecting the next reader experiment.
Do not compare the retrieval-only metrics directly to published Answer F1.

## Kaggle

Use the notebook in notebooks/PaperLens_Scientific_Retrieval_V2.ipynb.
Attach the complete scientific ranking dataset, the selected L12 BCE training
run (summary.json and checkpoint_epoch_4/), and frozen evidence results.
Enable GPU and internet. The notebook clones the scientific-ranking branch and
checks the frozen model weight checksum, dataset hashes, baseline candidate
agreement, and historical Evidence F1. Use the separate smoke results for
debugging only.

The comparison uses full source text from the pinned QASPER train split; gold
references are used only for provenance validation and evaluation, never as
model inputs. Candidate pools and score files are JSONL checkpoints. Reranking
is performed in independent GPU subprocesses and saves completed questions.
Run metadata locks dataset, code, settings and package versions. Preserve
scientific_retrieval_v2_results.zip privately for analysis or identical-session
resume. A changed runtime/config requires a fresh run directory. A resumed
archive cannot establish bitwise reproducibility on different hardware.

Model references:
- https://huggingface.co/BAAI/bge-reranker-v2-m3
- https://huggingface.co/Qwen/Qwen3-Reranker-4B
- https://huggingface.co/Qwen/Qwen3-Reranker-8B

The next experiment should compare the frozen reader using the strongest
development retrieval configurations against the historical fixed top-5
and adaptive policies. Then freeze the system and evaluate held-out papers.
