# b797 r1

Assumption taken for granted: the two views are interchangeable corrupted copies of one image, and the 16-d space the probe reads must itself be the predicted, isotropic-Gaussian space. I asked what follows if each part is false.

- c1: views need not both be corrupted. Masked context predicts the clean image's latent; SIGReg sits on clean latents. Removes the train/test mismatch (baseline never sees an all-ones mask).
- c2: probe space need not be the predicted space. 16-d bottleneck feeds a 64-d projector; prediction and SIGReg act there, only a variance anchor on the 16-d code.
- c3: target need not be the same image. After warm-up, also predict the clean latent of the nearest neighbour in learned embedding space.

Shared plumbing in all three: vectorised per-sample shift and masking, no 1500-step cap, time-based warm-up plus cosine learning rate, loop stops at 0.85 of budget measured from entry.

Thrown away: predictor conditioned on shift and mask (equivariance; digits gain little); EMA target encoder (LeJEPA works without it, costs steps); conv encoder (too slow on one thread); output whitening (rule 2).

No accuracy measured. Smoke runs were under heavy machine load (about 80 ms per step).
