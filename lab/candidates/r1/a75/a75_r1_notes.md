# a75 r1 notes

Reasoning: the baseline has three weaknesses I targeted separately. (1) encode() feeds full, unmasked images, but training views always drop 4 patches, so the probe sees an off-distribution input; the per-sample Python masking loop and the 1500-step cap also waste budget, and the shift is shared across the batch. c1 makes one view clean, varies the mask ratio, vectorises per-sample augmentation and uses the whole budget with cosine LR. (2) A single pair gives a noisy latent target; c2 uses LeJEPA-style multi-view leave-one-out centroid prediction with stronger SIGReg. (3) An MLP ignores spatial structure; c3 uses a small conv encoder plus shift-averaged encoding.

All three use the vectorised augmentation. Timing: a first-call warm-up of about 2 s exists (baseline shows it too), so loops stop at 0.8-0.85 of the budget.

Discarded: EMA target encoder (SIGReg already prevents collapse, adds cost); I-JEPA per-patch latent targets (too much machinery for 15 min); linear encoder (too close to PCA, unlikely to beat it); concatenating multi-layer features (breaks the 16-dim cap).
