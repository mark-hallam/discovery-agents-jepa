# b812 r1 notes

Assumption taken for granted: the two views are symmetric corruptions of the same image, and the probe-time input (clean, full mask) is "close enough" to them. If false, the encoder is being probed off-distribution and invariance is learned only between two damaged views.

- c1: asymmetric part -> whole prediction. Heavily masked context (4-10 patches) predicts the embedding of the unmasked shifted image, so clean inputs are in the training distribution.
- c2: challenge the isotropic-Gaussian target. With 10 clustered classes and 10 labels each, Gaussian shape may fight cluster structure; use variance + covariance penalties only.
- c3: challenge "a view comes from one image". Nearest-neighbour latent targets (in-batch, after warmup) add cross-image positives.

All three share infrastructure changes: vectorised per-sample shift and masking, time-based warmup/cosine LR, no step cap, 0.8 of budget.

Thrown away: shift-conditioned predictor (equivariance wastes the 16 dims on pose the probe does not need); SIGReg in a wider projector space (16-d output left unconstrained, scale risk); EMA target encoder (LeJEPA's point is not needing it; little time to tune); multi-view centroid (too close to c1).

Nothing here was scored; only the smoke test was run.
