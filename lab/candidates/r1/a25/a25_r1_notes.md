# a25 r1 notes

Observations from reading the baseline: (1) the probe encodes clean, unshifted, unmasked images, but training never shows the encoder one, so test inputs are off-distribution; (2) augmentation uses one shift per batch and a slow per-sample Python mask loop, and a 1500-step cap leaves budget unused; (3) SIGReg is applied directly to the probed 16-d features, forcing them to be isotropic, which discards the variance ordering that makes PCA-16 strong for a 10-shot linear probe; (4) constructing AdamW costs ~2-3 s on first use (lazy imports) before the baseline's timer starts, so all three candidates start the clock at train() entry.

- c1: clean view joins two masked views; all-pairs latent prediction; per-sample vectorised views; cosine LR over the full time budget.
- c2: I-JEPA style EMA target encoder on the clean image, mask-conditioned predictor, variable masking ratio (4-8 patches), SIGReg on online embeddings.
- c3: linear skip + MLP encoder; prediction and SIGReg moved to a 64-d expander so the 16-d features stay anisotropic.

Discarded: a linear-only encoder (too close to PCA in spirit, likely underfits); VICReg swap (just a regulariser swap); test-time augmentation averaging (risks time and adds little); pixel-target tricks (break the rules).
