# b884 r1 notes

Diagnosis: the baseline forces the probed 16-d code to be invariant to mask and shift, never sees an unmasked image in training, and learns nothing about which images belong together. PCA wins by simply keeping information.

Kept:
- c1: cross-image prediction. Target view comes from a pixel-space nearest neighbour half the time (manifold learning / label propagation idea). Risk: the kNN graph may be read as rule 2 territory; it only selects pairs, the encoder is still learned.
- c2: guillotine. Predict and regularise in a 64-d projection; probe the 16-d bottleneck below it. Tests "probe layer = prediction layer".
- c3: equivariant asymmetric JEPA. Masked context predicts full-image target, predictor conditioned on relative shift. Tests "embeddings must be view-invariant" and fixes the train/encode mask mismatch.

All three: vectorised per-sample views, no step cap, time-driven cosine lr (infrastructure, not the idea).

Thrown away: EMA target encoder (SIGReg already prevents collapse, adds lag in 30 s); test-time shift averaging (inference trick, not a training idea); swapping SIGReg for VICReg (same family, a setting); bigger encoder (not fundamental); cluster/prototype targets (close to k-means features); multi-block token predictor (too slow on one CPU thread).

Nothing was scored; only the smoke test was run.
