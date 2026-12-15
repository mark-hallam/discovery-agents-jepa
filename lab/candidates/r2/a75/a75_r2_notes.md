# a75 round 2 notes

Round 1 showed one clear lever: train on the clean, unmasked image the probe encodes (a72_c1 0.858, a25_c1 0.851, a55_c1 0.847). Architecture changes (conv, linear skip) and multi-view centroids did not help on their own. So all three candidates keep the "masked+shifted context predicts clean latent" core and each adds one different idea:

- c1 (optimisation/other): lower-variance features. Cosine LR, EMA (Polyak) encoder, two contexts per image with 0-6 drops, and encode() averages over the 9 one-pixel shifts.
- c2 (regularizer): anisotropic SIGReg target N(0, diag(s^2)), s_d ~ d^-0.5. Isotropic SIGReg weighs noisy directions as much as strong ones. PCA wins partly through its decaying spectrum.
- c3 (data-use): nearest-neighbour views. The predictor also predicts the clean latent of one of 5 pixel-space nearest neighbours. This gives a cross-image invariance signal, used only to pair views, not as features.

Discarded: conv encoder again (0.776/0.819 in r1), expander head (0.762), mask-conditioned predictor (0.679), bigger embedding then truncation (rule 5 risk), and kNN on learned embeddings (slower, unstable early).

Caveat: c1's TTA shrinks the feature scale (std about 0.4). If the probe is L2-regularised, that shrinkage could hurt.
