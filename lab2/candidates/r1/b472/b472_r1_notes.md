# b472 r1 notes

Taken-for-granted assumptions I named, and what follows if each is false:

1. "Both views must be corrupted." False -> c1: predict a clean view's embedding from heavily masked contexts. The baseline never trains on unmasked inputs yet is probed on them; this removes that train/test gap. Also averages 9 shifts at encode.
2. "The predicted space is the probed space." False -> c2: 16-d batch-normed bottleneck, prediction and SIGReg in a 32-d projector above it (projector-head effect).
3. "Embeddings should be isotropic Gaussian." False -> c3: digits are clusters; Gaussian marginals forbid clusters. Second-moment-only regularizer (variance + covariance) instead of SIGReg.

All three: vectorised masking, drop the 1500-step cap, time-based cosine LR, so the whole 30 s is used (a fourth hidden assumption: that 1500 steps is enough). This is shared plumbing, so it confounds attribution a little.

Thrown away: EMA target encoder (SIGReg makes it unnecessary, costs time); nearest-neighbour positives (risk of rule 2 feel, noisy early); conv encoder (slow on one thread); multi-block spatial latent prediction (too much to debug in 15 min); wider embedding then slicing to 16 (wasteful).

Nothing was scored; only smoke tests were run.
