# b664 r1 notes

Taken-for-granted assumptions I attacked, one per candidate:

- c1: "both views are corrupted". The probe sees clean images, so the target is now the clean-image embedding and SIGReg shapes the clean distribution; contexts are masked at two strengths.
- c2: "views come from one image". Borrowed from diffusion maps / graph manifold learning: the target is often a kNN neighbour image (shift-tolerant pixel kNN, later unioned with latent kNN). Neighbours only choose targets; the embedding is still the learned encoder. Risk: wrong-class neighbours blur 4/9, 3/8.
- c3: "target space equals output space". 16-d code predicts a standardised 256-d EMA-target hidden latent of the clean image (rate-distortion view): keeps information instead of over-invariance. Risk: early targets are near-random features.

All three: vectorised per-image shifts/masks, no 1500-step cap, cosine LR (shared plumbing, not the idea).

Thrown away: tuning lambda or mask ratio (settings, not ideas); conv encoder (8x8 too small to matter); VICReg swap for SIGReg (same assumption); quadrant-to-quadrant prediction (parts of a digit share little class info); test-time augmentation averaging (probe images are unshifted); mixup views (blurs classes); clustering/prototype targets (close to k-means features, rule 2 risk).

Nothing was scored; only smoke tests were run.
