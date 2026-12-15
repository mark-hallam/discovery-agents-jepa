# b572 r1 notes

Assumption taken for granted: the 16-d output must itself be the invariant, isotropic-Gaussian prediction space, with both views corrupted the same way and the target taken from the same image. Each candidate drops one part of that.

- c1: targets are the clean, unshifted image (what encode() sees); contexts are heavily masked (6 and 8 of 16 patches). Removes the train/test input mismatch and makes prediction harder.
- c2: prediction and SIGReg act in a 64-d expander space on top of the 16-d code, with only a light SIGReg on the code. The code need not be fully invariant.
- c3: after warmup, views also predict the embedding of their latent nearest neighbour in the batch, to pull class structure for the 10-shot probe.

All three: vectorised per-sample views, cosine LR, time-based stopping instead of the 1500-step cap.

Thrown away: EMA target encoder (LeJEPA's point is not needing it); shift-conditioned predictor (shift is a nuisance for the probe); conv encoder (too slow on one thread to tune blind); swapping SIGReg for a cluster prior (too close to k-means features, rule 2 risk).

Nothing was scored: only smoke tests were run, per the rules.
