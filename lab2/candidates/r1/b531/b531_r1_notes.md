# b531 r1 notes

Assumption taken for granted: the latent target is the same 16-d embedding of another *corrupted view of the same image*. If false, three separate fixes follow.

- c1: target is the clean image's embedding. Baseline never sees an unmasked image in training, yet encode() only sees clean ones. Masked views (6/16 dropped) predict clean; SIGReg on clean embeddings.
- c2: target need not be 16-d. Embedding also predicts a standardised 256-d hidden latent from an EMA target encoder on the clean image, pushing the bottleneck to retain more information (the thing PCA does well) rather than only invariant bits.
- c3: views need not share an image. Second view is one of 5 pixel-space nearest neighbours (or self), giving cross-image positives for class tightness. Neighbours are used only for pairing, never as features.

All three: vectorised masking, no 1500-step cap, cosine LR by elapsed time, stop at 0.82 of budget.

Discarded: swapping SIGReg for VICReg variance/covariance (Gaussian target may fight clusters; lower priority), transformation-conditioned predictor (shift invariance probably helps digits), conv encoder (too slow on one thread), latent-space nearest neighbours (unstable early).

Untested for accuracy by rule; c3 riskiest on rule 2 reading, c2 riskiest on stability.
