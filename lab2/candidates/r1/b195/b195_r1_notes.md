# b195 r1 notes

Structure I looked for: label is invariant to small shifts and to occlusion; the probe (10 labels per class, linear) rewards cluster-level, low-noise coordinates.

Kept:
- c1: shift invariance exact by construction (orbit pooling over 9 shifts, border flagged unknown), so views only carry masking; target is the clean embedding that encode() actually uses, removing the train/test mismatch.
- c2: diffusion-maps view. Predictor also predicts the latent of a pixel-space kNN neighbour, so the encoder learns slow eigenfunctions of the data graph. Caveat for the judge: the neighbour term predicts a different image; the same-image latent prediction term is retained. The kNN graph is used for pairing only, never as a feature.
- c3: challenge "embeddings must be Gaussian". Second-moment-only constraint permits clustered embeddings.

All three also vectorise masking, drop the 1500-step cap, and use a cosine learning rate (shared plumbing, not the idea).

Thrown away: global-pool CNN (loses layout); patch-token I-JEPA (too slow on one thread in 30 s); EMA target (SIGReg already prevents collapse); batch whitening layer (too close to rule 2); rotation/shear views (6 vs 9 risk); latent-space kNN (unreliable early).

Nothing was scored; smoke test only.
