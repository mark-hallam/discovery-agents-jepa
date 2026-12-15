# m05 notes (Area C)

I generated about eleven candidates around what population SIGReg "selects for". Computing S(u) for a Gaussian projection gave g(v) = (2v+1)^(-1/2) - 2(v+2)^(-1/2) + 3^(-1/2), and the key find was that g factors exactly as rho(v)(v-1)^2 with rho explicit, positive and decreasing. Averaging over the sphere then splits the loss into a scale error (tau-1)^2 with weight 1 and a shape error (spectral variance) with weight 2/(d+2), with attained constants. That yields a clean reversal: a perfect encoder mis-scaled by sqrt 2 is ranked below a rank-14 collapsed one in any dimension.

Web search turned up arXiv 2611.31216, which already has the 1/d dilution and the slice variance 2(d-r)/(r(d+2)) for the rank-r family. I therefore demoted "rank-r collapse costs O(1/r)" to a corollary and made the general-Sigma two-sided bound, the factorisation and the reversal against rescaling the claim. Novelty confidence is moderate, stated honestly in R1.md.

Dropped: MMD identity (known); O(d) invariance group (too easy); norm and pairwise-distance dependence via Kummer kernel (no payoff in time); universal scale profile and c* = 2.59 (elementary, likely in Limits of SIGReg); noise-encoder equal-loss pairs (trivial); whitened prediction loss equals average probe risk (CCA, LiDAR); whitened SIGReg (BHEP); Price-equation analogy (no theorem); finite-batch optimal variance below 1 (overlaps Prop. B.1).

Only one result submitted. Coq covers the deterministic core; Gaussian integral and sphere averages are in the written proof.
