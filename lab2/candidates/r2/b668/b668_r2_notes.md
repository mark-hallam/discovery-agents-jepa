# b668 round 2 notes

Assumption everyone takes for granted: that a deep MLP trained toward an isotropic Gaussian at exactly 16 dims is the right shape for 1,300 images. PCA-16 (linear, variance-ordered, any marginal shape) still wins, so each candidate attacks one part of that, all on top of the best round-1 stepping stone (contexts predict the CLEAN image's embedding, 0.843).

- c1: linear skip path + zero-init MLP residual, EMA weights for encode(). Linear bias where data is scarce.
- c2: SIGReg replaced by VICReg-style variance hinge + decorrelation, so clustered, multimodal embeddings are not penalised as non-Gaussian.
- c3: 64-d training latent with a Matryoshka prefix loss; encode() returns the first 16 dims (PCA-like ordering of importance).

All three now count setup time (about 2.5 s on this loaded box, before the first step) against the budget, which the round-1 file did not.

Discarded: test-time shift averaging (small gain, likely); nearest-neighbour targets (scored below clean-target in round 1); action/shift-conditioned predictor and complementary disjoint views (both scored worst in round 1); larger SIGReg weight (only a tuning change).
