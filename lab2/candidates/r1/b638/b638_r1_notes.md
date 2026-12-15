# b638 r1 notes

Assumption everyone takes for granted: the two views are symmetric, overlapping corruptions of one image, and the embedding should be an isotropic Gaussian. I asked what happens if each part is false.

- c1: symmetry is false. encode() only ever sees a clean, unshifted image, which the baseline never trains on. Make the clean image the prediction target and mask the contexts much harder.
- c2: overlap is false. Complementary masks share no pixels, so prediction can only succeed through global content (identity, style). A full-image target keeps test inputs in distribution.
- c3: Gaussianity is false. Classes are clusters; SIGReg penalises multi-modal projections. Use a variance and covariance term only.

All three: vectorised per-sample shift and mask, no 1500-step cap, time-based warmup and cosine LR, stop at 85% of budget.

Thrown away: linear encoder (too close to learned PCA, likely ties it at best); wide projector head with the 16-d bottleneck left unregularised (risk of rank collapse in the bottleneck); affine/rotation augmentation (plausible but it is a setting of the views idea, kept for a later round); transformation-conditioned predictor (keeps nuisance information the probe does not want).

Nothing was scored; only the smoke test was run.
