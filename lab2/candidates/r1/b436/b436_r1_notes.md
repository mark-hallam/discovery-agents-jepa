# b436 r1 notes

Assumptions I questioned: (a) both views must be corrupted, (b) positives must come from the same image, (c) the latent should be an isotropic Gaussian.

- c1: masked view predicts a clean view's latent, so the encoder is trained on the unmasked inputs it sees at test time (baseline has a train/test input gap). Encode averages over the 1-pixel shifts.
- c2: nearest-neighbour targets from a latent kNN graph (mean-shift / clustering tool). Adds within-class invariance that augmentation cannot give.
- c3: SIGReg replaced by coding-rate maximisation (rate-distortion, MCR2) on the unit sphere. Prevents collapse without forbidding clusters.

All three: vectorised views, time-based steps with cosine LR (the baseline stops at 1500 steps, well inside 30 s).

Thrown away: conv encoder (tuning, not fundamental); EMA target encoder (SIGReg already prevents collapse); mixup-equivariant predictor (pushes toward linearity, i.e. toward PCA); left-half to right-half prediction (halves of an 8x8 digit share too little); VICReg covariance term (too close to c3); pixel-space kNN graph (borderline on rule 2, used latent kNN instead); just more steps alone (not an idea).

Nothing was scored: only the smoke test was run, so all expectations are untested.
