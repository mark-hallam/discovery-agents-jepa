Reasoning (b175, r1)

The probe sees clean, unmasked images with only 10 labels per class, so the embedding must behave well on clean inputs and put class identity in a few well-scaled directions.

- c1: the baseline predicts masked from masked and never trains on the clean input that encode() uses. I made the target a clean, differently shifted image, used three harder context views per target, removed the 1500-step cap, added a cosine LR and returned a Polyak-averaged encoder.
- c2: SIGReg forces the 16-d output itself to be an isotropic Gaussian, which may blur cluster structure. I moved prediction and SIGReg to a 64-d projector head, with only a weak SIGReg on the bottleneck.
- c3: part-to-part prediction (visible patches predict the EMA target's embedding of the hidden patches), mask-conditioned predictor, VICReg variance and covariance term instead of SIGReg.

All three vectorise view generation (precomputed shift bank, per-sample shifts) to get more steps in 30 s.

Thrown away: conv encoder (slower per step on one thread, unsure gain on 8x8); pixel-level decoder (breaks rule 1); normalising outputs with dataset statistics (too close to fitted whitening); per-patch token transformer (too slow for budget).

Nothing was scored; only the smoke test was run.
