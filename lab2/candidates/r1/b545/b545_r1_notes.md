# b545 r1 notes

Diagnosis: the baseline loses to PCA-16 probably because (a) the prediction loss forces invariance to masking, discarding detail in the 16-d output, (b) targets are masked views while test inputs are clean, (c) a Python per-sample mask loop and a 1,500-step cap waste the budget.

Shared plumbing in all three: vectorised per-sample shift and mask, time-based warm-up plus cosine LR, no step cap, stop at about 85% of budget.

- c1: four heavily masked views (6/16 dropped) predict the embedding of one clean view. Target is information-rich and matches test-time input.
- c2: prediction happens in a 64-d projected latent; SIGReg on both the 16-d embedding and the 64-d latent. Projector absorbs invariance so the probed 16-d keeps detail.
- c3: after warm-up, each view also predicts its nearest in-batch latent neighbour's embedding (ramped to 0.5 weight), to tighten class clusters for the 10-shot probe.

Thrown away: EMA target encoder (SIGReg already prevents collapse, less novel here); conv encoder (slow on one thread, 8x8 is tiny); rotation/noise augmentations (risk 6/9 confusion); test-time view averaging (not a training idea); anything PCA-like (rule 2).

Nothing was scored; only smoke tests were run.
