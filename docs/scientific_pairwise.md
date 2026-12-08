# Pairwise scientific relevance experiment

Use the existing verified training/validation data and pinned starting model.
`--objective pairwise` deterministically pairs each positive with up to two hard
and one random weak negative from its own question and paper. It minimizes
`softplus(negative_logit - positive_logit)`; BCE remains the default. Evaluation
and checkpoint selection use the unchanged frozen top-20 validation candidates.

A pairwise batch of four means eight cross-encoder sequences. Use four pairs per
batch to match the maximum eight sequences in the optimized BCE runs. Different
sampling and optimizer step counts mean this is a training-recipe comparison,
not a pure loss-only ablation. Run at most six epochs, with patience two and
learning rate 1e-5, from the same pinned pretrained MiniLM-L12 checkpoint (not the
already fine-tuned checkpoint). Use a new output directory. Report the number of
optimization examples and planned steps from the summary; pairwise and BCE losses
are not comparable. Weak negatives may include legitimate evidence; the ranking
objective does not calibrate relevance probabilities. Keep the best BCE checkpoint
unless the pairwise recipe improves the prespecified internal selection metric.
No official validation/test data may be used for training or selection.
