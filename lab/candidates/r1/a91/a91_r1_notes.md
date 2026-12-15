# a91 r1 notes

Starting principle: the probe sees clean full images and has 10 labels/class, so the ideal embedding is (a) defined on clean images, (b) invariant only to nuisance it will actually meet, and (c) ordered so the strongest, most stable factors dominate. PCA wins on (c) and (a) for free. The baseline breaks all three.

- c1 (given dropped: "the embedding should be isotropic"): SIGReg toward a fixed decaying spectrum, so the scale-sensitive prediction MSE ranks predictable content into high-variance dims. Whitening amplifies noise dims for a few-shot probe.
- c2 (contradiction removed: train on masked, test on clean): masked/shifted context predicts the same encoder's clean-image embedding.
- c3 (tool from group theory / world models): predictor conditioned on both views' shift and mask, so the predictor handles equivariance and the encoder need not discard information.

All three also vectorise masking (per-sample shifts) and use a time-based cosine LR over 0.8 of the budget.

Thrown away: linear encoder (too close to a fitted projection, and SIGReg would whiten it); EMA teacher (SIGReg already prevents collapse); bigger encoder (budget-bound, ~600 steps); per-dim variance reweighting at encode time from cross-view correlation (borderline rule 2); multi-crop with more views (slower steps, same idea as c2).
