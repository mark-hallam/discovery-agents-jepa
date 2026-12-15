# b868 r1 notes

Assumptions I questioned: (1) both views must be corrupted, although the probe only sees clean images; (2) the 16-d probe space must itself be the invariant Gaussian space; (3) single noisy targets and last-iterate weights are fine. Also noted the baseline stops at 1500 steps and uses one shift per batch, so all three use the full budget (cosine decay) and vectorised per-sample shift/mask.

- c1: clean-image latent as prediction target, encoder trained on test-distribution inputs.
- c2: prediction and SIGReg in a 64-d projector space above the 16-d bottleneck (BatchNorm output, weak SIGReg on bottleneck for rank).
- c3: 4 views predict their centroid; Polyak/EMA weight averaging (stochastic approximation).

Thrown away: nearest-neighbour positives (borderline on rule 1, false positives early); patch-level I-JEPA targets (too heavy for an MLP on 8x8 in 15 minutes); shift-conditioned equivariant predictor (shift invariance probably helps the probe); VICReg covariance loss replacing SIGReg (just a regulariser swap); heavier masking alone (a setting, not an idea); test-time view averaging (uncertain gain, mismatched inputs).

Nothing was scored; only smoke tests were run.
