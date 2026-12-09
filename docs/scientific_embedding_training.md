# Scientific embedding fine-tuning

Continue on `scientific-ranking`. Reuse the verified `scientific_ranking_dataset.zip` (manifest/train/validation JSONL). Do not put training data or weights in Git. Reserve the original 50 pilot papers and the official validation/test splits. The 88-paper internal validation split has already been used for model selection.

Initialize the pinned BGE-small SentenceTransformer without query prefixes, preserving its pooling and 512-token truncation. Explicit triplets use at most two mined hard negatives and one random negative per positive, within a question and paper. Identical normalized positive/negative text is excluded. Other unannotated passages can still be relevant. Optimize cosine-margin triplet loss (margin 0.2), AdamW, learning rate 1e-5, linear warmup/decay, FP16 CUDA, seed 42, up to five epochs, patience two. Default batch eight triplets = 24 sequences; reduce if necessary. No claim of calibration.

Validation reconstructs **all** chunks from each internal validation paper at the pinned dataset revision. Saved validation question IDs, evidence, candidate text, split membership and hashes are checked. The frozen candidate pool is never the retrieval search space. Evaluate exact-text paragraph evidence F1/recall/hit at 1,3,5,10,20 with the existing scorer. Epoch-zero parity reports how many top-20 candidate sets/orders match the original pool. Use the new measured baseline if they differ and investigate large differences before comparing to historical results. Selection maximizes text-evidence Recall@20; ties retain the earlier checkpoint, including pretrained epoch zero. No official held-out or Answer F1 claims.

```bash
python -m scripts.train_scientific_embedder --device cuda --epochs 1 --smoke --output reports/embedder_smoke
python -m scripts.train_scientific_embedder --device cuda --epochs 5 --patience 2 --batch-size 8 --output reports/scientific_embedder
```

The smoke run trains on 128 triplets and two validation papers, not comparable with full training. Full training records all epoch reports and retains only the best improved checkpoint (new weights are written and summary committed before deleting old weights). During replacement both checkpoints briefly occupy disk. If no improvement, no trained weights are exported. Checkpoints use the SentenceTransformer format, not a standalone classifier. Save the report, selected checkpoint and original training-data ZIP privately after training. Do not change the deployed index until combined retrieval/reranking evaluation is complete; a changed embedding model requires re-embedding the QASPER corpus. SciFact is unaffected.
