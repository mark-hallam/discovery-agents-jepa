# b637 r1 notes

Structure of the problem: the probe sees clean, centred images, labels are invariant to 1-pixel shifts, and with 10 labels per class what matters is that same-class images sit together. The baseline hopes all this is learned; it also uses one shift for the whole batch, a slow per-sample mask loop, and never shows the encoder a clean image.

Kept:
- c1: translation handled by construction (shared conv filters + pooling); masked context predicts the clean image's embedding.
- c2: question the assumption "two views = same image". Targets are latent nearest neighbours, re-mined from the encoder itself.
- c3: Reynolds operator (invariant theory): encoder averaged over the 9-shift orbit, so invariance is exact; prediction is between complementary halves.

All three: per-sample shifts, vectorised views, cosine schedule on elapsed time, 32 SIGReg directions (measured: SIGReg and convs dominate step cost; about 1000 steps fit in 30 s).

Thrown away: two-layer conv stack (5x too slow on one thread); shift-conditioned (equivariant) predictor, which preserves nuisance information the probe does not want; EMA target encoder (SIGReg already prevents collapse, EMA slows a 1000-step run); pixel-space kNN pairs (too close to a fitted, non-learned feature); larger embeddings projected down (rule 2 risk).

Untested claims: no accuracy was measured, per the rules.
