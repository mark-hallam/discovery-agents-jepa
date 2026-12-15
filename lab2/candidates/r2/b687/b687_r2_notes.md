# b687 round 2 notes

Assumption everyone takes for granted: the anti-collapse prior should make the embedding an isotropic Gaussian. Round 1 showed dropping it (second-moment-only reg, b638_c3, 0.920) is the big lever; b638_c1 had the same vectorised views and cosine LR but SIGReg and got 0.842, so the regulariser, not the speed-up, carries the gain. All three candidates keep that regulariser and test one further change each:

- c1: clean unshifted target predicted by two masked, shifted contexts (round 1's second-best direction, +0.04 under SIGReg) combined with the moment regulariser.
- c2: small CNN encoder instead of an MLP (translation/patch structure built in), sized to roughly MLP cost so step count stays similar.
- c3: nearest-neighbour latent targets (mined over all 1,300 clean embeddings after a 30% warm-up), which under SIGReg gave ~0.82 but may work better once the embedding is free to cluster.

t0 now starts before model construction so the budget covers set-up overhead.

Thrown away: test-time shift averaging (mixes with c1's clean-target idea, muddles attribution), a 64-d expander (b161_c2 failed), EMA encoder plus centroid targets (my r1_c3, 0.748), stronger whitening losses (W-MSE; too close to c3 of b638).
