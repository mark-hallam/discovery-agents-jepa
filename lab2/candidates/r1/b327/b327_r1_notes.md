# b327 round 1 notes

Diagnosis of the baseline: (a) the encoder never sees a clean image in training but is probed on clean images; (b) SIGReg and invariance act directly on the 16-d code, which may discard class detail; (c) single-view targets are noisy; (d) the per-sample Python masking loop and 1500-step cap waste the 30 s budget.

All three candidates vectorise masking/shifting, shift per sample, use the full time budget and a time-based cosine LR.

- c1: masked context predicts EMA target-encoder embedding of the clean image; encode with EMA weights. Fixes (a).
- c2: conv encoder, 16-d bottleneck with non-affine BatchNorm, prediction and SIGReg in a 64-d projector space. Fixes (b).
- c3: 6 views (2 global, 4 local), all predict the global-view centroid. Fixes (c).

Considered and dropped: token-level I-JEPA with a transformer (too slow/complex for 30 s on one thread); VICReg-style covariance loss instead of SIGReg (too close to fitted whitening in spirit, less novel); larger shifts/noise augmentations (a setting, not an idea); k-means/prototype targets (risk against rule 2).

Nothing was scored: only the 3-second smoke test was run, so all expected gains are untested hypotheses.
