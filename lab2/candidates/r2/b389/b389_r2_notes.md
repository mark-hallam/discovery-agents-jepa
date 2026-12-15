# b389 r2 notes

Key finding: evaluate.py's probe StandardScales every embedding dim before logistic regression. So any per-dim gain is erased; my r1 Wiener-gain (0.841) never reached the probe, and PCA-16 is effectively whitened too. With whitened features, L2 logistic is rotation invariant, so only the subspace content counts, and each of 16 dims gets equal weight.

- c1: keep the derived gain but make it survive the scaler. Canonical axes from a diagonal predictor (a_i -> rho_i), Bayes feature scale sqrt(rho_i), then a fixed Hadamard mix: equal |entries| = 1/4 give every output dim identical variance, so the scaler is a no-op and the spectrum stays signal-ordered.
- c2: equal weight per dim means shared nuisance (slant, size, thickness, contrast) costs class capacity. Independent style per view makes it unpredictable.
- c3: conv encoder (weight sharing) on the best r1 objective.

All build on b649_r1_c3 (complementary halves, clean target, second-moment reg).

Discarded: output fewer than 16 dims (rank-9 class subspace argument, too risky); random rotation instead of Hadamard (diag only approx equal); spectrum-target regulariser (guessed exponent); test-time view averaging.
