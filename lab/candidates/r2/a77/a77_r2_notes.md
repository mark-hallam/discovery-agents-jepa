# a77 round 2 notes

All three build on the best round-1 candidate (a72_r1_c1, 0.858: shifted+masked context predicts the clean image's latent), since it is within 0.01 of PCA-16, and each adds one separate idea.

- c1 (regularizer): SIGReg toward an anisotropic Gaussian with a fixed decaying spectrum. PCA's edge with a 10-shot L2 logistic probe may come from its ordered variance: strong directions dominate and noisy ones stay quiet. Isotropic SIGReg makes all 16 dims equally loud. A fixed prior spectrum is not fitted to X, so rule 2 holds.
- c2 (views/target): the target is the mean latent over the 9 clean one-pixel shifts, and encode() averages over shifts as well, to marginalise jitter nuisance.
- c3 (optimisation): warmup plus cosine LR and Polyak/EMA encoder weights, to reduce iterate noise.

Discarded:
- Stop-grad multi-context: a55 already scored 0.847.
- Linear-skip and conv encoders: about 0.82 in round 1.
- Expander-space SIGReg: 0.762.
- Linear predictor: weak rationale.
- Stacking all of the above in one file: it would confound the attribution.
