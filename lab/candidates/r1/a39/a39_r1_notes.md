# a39 r1 notes

Anomaly followed: the baseline trains only on masked views (4/16 patches dropped, mask channel partly zero) but encode() feeds full images with mask=ones, an input never seen in training. Two candidates attack this from different sides.

- c1 (views): target view = clean shifted full image (exact test-time input); predictor maps masked-context latent to it. Removes the train/test mismatch directly.
- c2 (architecture): PCA-16, a linear map, beats the MLP. Add a learned linear skip path with a small-initialised nonlinear residual, so JEPA starts near-linear.
- c3 (views): assumption challenged: views should overlap. Baseline views share most pixels, so prediction can lean on low-level overlap. Use complementary disjoint halves; encode() averages over fixed half-views to stay in the training distribution.

Thrown away:
- Anisotropic spectrum instead of SIGReg isotropy: the probe applies StandardScaler per dimension, so per-dim scale is erased.
- Removing the 1500-step cap: timing showed the baseline is already time-bound (~26.6s).
- Polyak weight averaging / cosine LR: plausible small gain, not a fundamental change.
- Mask-conditioned predictor: weaker version of c1's fix.

Smoke-test note: all files (and the baseline) overshoot a 3s smoke budget to ~5-6s on a heavily loaded machine (first-step warmup); well inside 1.25x at 30s.
