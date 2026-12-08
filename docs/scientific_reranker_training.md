# Scientific reranker training

Train only on the generated, checksum-verified QASPER training split. The
historical 50-paper pilot is excluded; official validation/test are not loaded.
The 88-paper internal validation set contains frozen top-20 BGE candidates.
Baseline and epochs use the same exact-text scorer and FP32 evaluation; the
best F1@3 wins, with ties favoring the earlier model. Epoch zero is the original
pinned MiniLM; if it wins, there is no trained checkpoint to adopt. Training
uses weighted BCE (negative/positive ratio), AdamW, linear warmup/decay, gradient
clipping and optional CUDA FP16. Scores are uncalibrated. Weak labels are noisy.

```bash
python -m pytest tests/test_scientific_ranking_training.py -q
python -m scripts.train_scientific_reranker --data data/qasper/ranking_smoke --allow-smoke --epochs 1 --output reports/ranking_smoke
python -m scripts.train_scientific_reranker --data data/qasper/scientific_ranking --epochs 3 --output reports/scientific_reranker
```

Use a fresh output directory for each run. `summary.json` records the provenance,
per-epoch metrics and selected checkpoint; `epoch_*_questions.json` contains
paired scores. Only epochs improving on the previous best are saved. Preserve
the output privately on Kaggle or download it. Do not commit weights or training
data to Git. This script does not resume interrupted training or alter the API.
CUDA kernels can be nondeterministic despite seeding. If GPU memory is exhausted,
restart with a new output directory and `--batch-size 8 --eval-batch-size 8`.
A held-out comparison is required before production adoption.
