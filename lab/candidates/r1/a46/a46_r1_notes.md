# a46 r1 notes

Method lens: safety margins, redundancy, established practice.

Shared hardening in all three: vectorised per-sample views (the baseline's per-sample Python loop wasted time and shifted the whole batch together), a 0.8x time deadline (first torch step costs ~2s of fixed overhead, so the full 30s runs finish near 25-27s), grad clipping, and a non-finite-loss skip plus nan_to_num on output.

- c1: EMA target encoder with stop-grad (BYOL / I-JEPA practice), lightly masked target vs 4-patch context; SIGReg kept as a second collapse guard; warmup + cosine LR.
- c2: learned linear skip in the encoder (linear floor plus residual MLP initialised to zero); variable 0-6 patch drop so the clean encode-time view is in-distribution; each view predicts two others via a mask-conditioned predictor.
- c3: redundant regularisers: SIGReg with 128 directions plus VICReg variance hinge and covariance decorrelation; residual predictor.

Considered and dropped: target-side whitening/standardisation of embeddings at encode time (too close to fitting a whitening on X, rule 2); larger encoder (fewer steps in budget); pixel-space auxiliary loss (breaks rule 1); 256 SIGReg directions (halved step count).

No accuracy measured; smoke test only.
