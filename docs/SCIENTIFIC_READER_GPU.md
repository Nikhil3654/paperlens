# PaperLens scientific reader — GPU QLoRA

This is an alternative to the TPU notebook. It keeps the same pinned Qwen3-4B model revision, dataset split, prompt, rank-16 query/value adapters and three-epoch AdamW schedule. Base weights use double-quantized NF4, with FP16 compute on T4 and BF16 on supported newer GPUs. The matched comparison uses the identical quantized base on each side. TPU BF16 and GPU NF4 results and optimizer checkpoints are not directly interchangeable.

## Kaggle

Import the standalone `notebooks/PaperLens_Scientific_Reader_GPU.ipynb`. Select GPU T4 x2 (one GPU is supported), enable internet, and keep notebook and datasets private. Attach the training ZIP `scientific_reader_training_dataset.zip` and frozen development ZIP `paperlens_reader_benchmark.zip`. A single private Kaggle dataset holding both is sufficient. A new account can upload the existing local archives or use legitimate private sharing. Do not publish reference answers or predictions. No retrieval checkpoints, GitHub checkout or TPU setup are used.

The notebook preserves the existing CUDA PyTorch stack and installs the model libraries. It checks input checksums and paper splits, downloads one shared copy of the pinned model, and starts one worker per visible selected GPU. The first model download is about 8 GB, and Kaggle provisioning and actual runtime depend on available compute. A locally mounted matching model snapshot may be specified using LOCAL_MODEL instead. Full weights are never placed in the notebook output.

MODE="train" starts training directly. The first actual optimizer update verifies changed parameters and reloads the checkpoint from disk. The total effective batch size is eight, including gradient accumulation, on one or two GPUs. The assistant-only loss uses the model's selective vocabulary projection, with no padded training inputs. The default schedules up to one epoch per launch and stops at a configurable training-loop time limit (MAX_MINUTES), checking the deadline after each optimizer update. The model download and validation time are additional. All optimizer updates from completed batches are saved at update 1, every 20 updates by default, at deadline, and at epoch boundaries. Select the lowest validation loss across all three epochs.

Preserve `/kaggle/working/reader_gpu/reader_checkpoint.pt` before ending the session. Kaggle's Save & Run All starts a new clean session; attach a previous committed output or a private dataset containing the prior checkpoint. For interactive runs download the checkpoint while the session is alive. Keep the same notebook code, precision, device count, input bytes and hyperparameters. Use RESUME="auto" or explicitly point to a single attached GPU checkpoint. GPU checkpoints do not resume the TPU optimizer state. Use only trusted checkpoints produced by this notebook.

After three epochs, set MODE="evaluate", attach the checkpoint output if needed, and run all cells. Evaluation compares the same NF4 model with the selected LoRA adapter disabled/enabled on 253 frozen development prompts, with a paired bootstrap by paper. Evaluation checks that each question has one prediction. Predictions are checkpointed independently on each GPU. Download `scientific_reader_gpu_results.zip`, `reader_adapter.zip`, and keep the GPU training checkpoint. The historical 14B Qwen3 one-pass F1 of 36.23 and abstention-review F1 of 37.63 are reference points. The controlled base-vs-trained 4B comparison is the primary result; the 253 questions are internal development, not official held-out test scores.

Local regression tests cover the input bundle reader, prompt formatting, paired scoring and exact multi-GPU batch assignment:

```
python -m unittest discover -s tests -p test_scientific_reader_gpu.py -v
```

No actual CUDA run is established by these CPU tests.
