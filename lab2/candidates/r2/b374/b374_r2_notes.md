# b374 round 2 notes

Round 1 showed two independent wins over the baseline: replacing SIGReg's Gaussian shape prior with a coding-rate (logdet) term (0.877), and changing the target (clean image 0.848, nearest-neighbour "kin" 0.861). These were never combined, and SIGReg plausibly fought both target changes because they create clustered, non-Gaussian latents.

- c1: coding rate + views predict the clean image latent (probe input is in training and in the rate term).
- c2: coding rate + mutual-nearest-neighbour targets (mutual kNN cuts cross-class hub neighbours).
- c3: new formulation. For Gaussian latents, JEPA prediction is a mutual-information estimate: I = 1/2 logdet Cov(z_b) - 1/2 logdet Cov(residual). Using that as the loss on standardised latents is scale-free and anti-collapse by itself, and weights every direction by log(1/(1-rho^2)).

Thrown away: annealing eps in the coding rate (just a setting); linear-plus-correction encoder with coding rate (likely capped near PCA); affine-warp views (scored 0.815, slow); complementary zero-overlap views (0.713); MCR2 cluster-split rate term (needs pseudo-labels, closer to k-means features, rule risk); full-batch training on all 1,300 images (minor).

Timing: smoke shows about 1.3s fixed import overhead; loops stop at 0.82 of budget.
