# b649 r1 notes

Thought experiment: the ideal embedding is invariant to shift and occlusion, distinguishes digit identity, and is tight within class (the probe has 10 labels per class).

Assumptions I dropped:
- c1: "both views are corrupted". The probe only ever sees clean images, which the baseline never trains on. Target is now the clean image's latent; contexts are heavily masked.
- c2: "the positive is the same image". Borrowed graph diffusion from manifold learning: predict the latent of a nearest neighbour in the learned space, refreshed every 150 steps after a warm-up.
- c3: "embeddings should be Gaussian". Ten classes are a mixture, so SIGReg fights the structure we want. Replaced with a second-moment constraint (variance and decorrelation only), plus spatially disjoint complementary views.

All three: vectorised per-sample shift and masking, time-based cosine schedule (the baseline's 1500-step cap wastes most of the budget).

Thrown away: shift-equivariant predictor conditioned on the shift (preserves nuisance information the probe does not need); patch-token transformer I-JEPA (too slow on one CPU thread); EMA target encoder (SIGReg already prevents collapse); test-time shift averaging (a patch, not a principle); hyperspherical embeddings (StandardScaler in the probe undoes it).

Untested for accuracy, by the rules. Smoke tests pass; a fixed ~3 s first-call overhead was seen at short budgets.
