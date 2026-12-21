# Scientific reader fine-tuning on Kaggle TPU

## Experiment

Fine-tune Qwen3-4B (pinned model revision in the script) with BF16 LoRA on query and value projections. Base weights are frozen and replicated across all local TPU devices. Each device processes one row per batch; gradients are reduced across the devices. Run three epochs with deterministic shuffling, rank 16, alpha 32, AdamW, learning rate 1e-4 with warmup and decay, gradient clipping and answer-only cross entropy (each example has equal weight). Prompt and padding tokens do not contribute to the objective. Select the lowest validation loss checkpoint on 75 disjoint papers. All 3,234 training examples and 366 validation examples fit within the configured sequence and target budgets for the reconstructed export.

Evaluate the selected adapter and the frozen model on identical Qwen4B-depth-80 unique-top-10 passages and identical non-thinking type-aware prompts. Use greedy generation with a 256-token budget. The 253 questions from the 88 internal development papers are excluded from training and checkpoint selection. This is an internal benchmark, and the archive is checked by SHA-256. The prior 14B one-pass Answer F1 was 36.23; its abstention-review variant reached 37.63. Those are historical comparison points with different model sizes, numerical precision and (in the second case) generation policy. The controlled before/after 4B comparison, including a 4,000-draw paired paper bootstrap, is the main result. Evaluate on the official QASPER test set only after the final system is fixed.

## Run

Import `notebooks/PaperLens_Scientific_Reader_TPU.ipynb` into a private Kaggle notebook. Enable internet and select a TPU with adequate per-device memory. Attach the private `scientific_reader_training_dataset.zip` and `paperlens_reader_benchmark.zip` (or extracted equivalents). No GitHub access is required for notebook execution. Keep benchmark data and outputs private.

The notebook installs only Hugging Face file and tokenizer utilities. It uses the runtime's existing JAX/TPU stack. The script supports a single-host runtime and checks physical device type. The frozen model download is roughly 8 GB and each device needs memory for its replica and activations. Actual TPU memory, compilation time and throughput vary by runtime, so perform the smoke test before committing to a full run. CPU regression tests do not establish full-model TPU compatibility.

1. Set MODE to "smoke". Run all cells. Expect an actual adapter update and a checkpoint round trip. This separate directory is for the smoke test only.
2. Set MODE to "train", EPOCHS_THIS_RUN to 1. Run all cells. The script automatically resumes the current output checkpoint, or a single attached previous checkpoint if RESUME is "auto". It saves at initialization of training's progress after update 1, then every 50 steps and at epoch boundaries. Set MAX_MINUTES to limit training-loop duration; the run checkpoints at a batch boundary after the deadline. Leave extra time for model download, compilation and Kaggle output saving. A validation pass or a slow compiled step can run over the deadline.
3. Preserve output using Kaggle's committed version outputs or download the checkpoint NPZ while the session is alive. A local /kaggle/working file alone is not durable across kernel resets. Attach the previous version output (or a private dataset with reader_checkpoint.npz) to resume on the same TPU device count. Keep the notebook source, hyperparameters and input files fixed. If two archives contain checkpoints, set RESUME to the exact input path.
4. Repeat training until three epochs are completed. If a run stops at the time budget before finishing an epoch, run again. The schedule is defined for all three epochs from the beginning.
5. Set MODE to "evaluate". Run all cells. A completed checkpoint is required. No additional optimizer updates occur. Predictions are saved after each batch, and attached predictions from the same checkpoint can also be reused. Scores include Answer F1, exact match, answerability accuracy among determinate questions, false and missed abstentions, answer-type breakdown, invalid/empty and generation-limit counts, and paired confidence intervals.
6. Download scientific_reader_tpu_results.zip, reader_adapter.zip and reader_checkpoint.npz. The adapter ZIP holds PEFT-format tensors and the model-revision/config information. The checkpoint includes optimizer moments, shuffle position, best adapter and training metadata. Do not commit dataset archives, model weights, or private per-question answers to GitHub.

## Local checks

The repository tests use tiny randomly initialized Qwen3-shaped weights and are skipped when optional JAX/tokenizer dependencies are unavailable. For an optional multi-device CPU check, set JAX_NUM_CPU_DEVICES=2 before Python starts on a JAX version supporting that variable. Run:

```text
python -m unittest discover -s tests -p test_scientific_reader_tpu.py -v
```

The full BF16 TPU experiment must run separately on Kaggle.
