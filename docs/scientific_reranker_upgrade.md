# Scientific reranker model comparison

Reuse the existing checksum-verified training pairs and frozen validation candidates.
The previous L6 run selected epoch 1 (internal F1@3 0.232301). Keep that output
separate. A larger model is a candidate, not a guaranteed improvement.

The existing runner accepts `--model REPO --revision SHA` for a single-logit
Hugging Face sequence classifier. Both flags are required together. Remote custom
code remains disabled. Without the flags the original pinned L6 is used. The
manifest validation is unchanged: the data preparation provenance still records
its original models, while each training report records its actual starting model.

`--epochs 6 --patience 2` allows six epochs but stops after two consecutive epochs
without a strict improvement in internal Evidence F1@3 (including epoch zero).
Earlier checkpoints win ties. Early stopping marks the run complete and records
the stop reason. The learning-rate schedule is planned for the maximum epoch
count, not for the eventual stopping epoch. The summary also records parameter
count and wall-clock training and validation durations; those durations are not
end-to-end search latency.

Compare L6 and L12 at the same batch size, learning rate, seed, loss and epoch cap.
Optionally compare the BGE reranker base using its previously tested pinned revision
`2cfc18c9415c912f9d8155881c133215df768a70`. Larger models may need smaller batch
sizes on a T4. Record changes in batch size as a confound. Use distinct output
folders; do not overwrite or resume an existing run. Use the smoke dataset first.
No official QASPER validation/test data may be used for tuning. Final adoption
requires an independent held-out comparison and application latency measurements.
