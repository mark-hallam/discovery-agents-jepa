# b161 r1 notes

Assumption everyone takes for granted: a JEPA here means "two corrupted views of the same image, predicted in the same 16-d space that is forced to be an isotropic Gaussian". I questioned each clause.

- c1 (both views corrupted is false): target is the clean image embedding, which is what encode() sees at test. Contexts are masked harder (8/16). Removes train/test input shift.
- c2 (prediction space = embedding space is false): 16-d code feeds a 64-d projector; prediction and SIGReg live there, only weak SIGReg on the code. Gaussianising 16 dims fights class clusters; the projector absorbs it.
- c3 (same image is false): after warmup, half the targets are views of latent nearest neighbours. Aims at class clustering for the 10-shot probe.

All three: vectorised per-sample shift/mask, no 1500-step cap, time-based warmup + cosine LR, stop at 85% of budget.

Thrown away: EMA target encoder (stability is not the bottleneck with SIGReg); transformation-conditioned predictor (equivariance; less direct for a linear probe); conv/patch encoder (time risk on one thread); multi-view mean target (a setting of the baseline); BatchNorm on the output (too close to fitted whitening).

Nothing was scored; only smoke tests were run.
