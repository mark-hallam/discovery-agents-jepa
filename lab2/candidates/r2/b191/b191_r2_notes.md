# b191 round 2 notes

Assumption taken for granted: the latent should be an isotropic Gaussian computed from a single view under the baseline's nuisance set. Round 1 showed invariance-style changes (clean target) help and information-preserving ones (equivariance, disjoint views) hurt, so all three keep the clean-target idea and push in different directions.

- c1: richer nuisances. Contexts are small affine warps (rotation, scale, shear, sub-pixel shift) plus masking, predicting the clean embedding. Style variation is what PCA wastes dimensions on.
- c2: drop Gaussianity. SIGReg replaced by a mean/covariance-only regulariser, plus latent nearest-neighbour clean targets after warm-up, so clusters can form. Riskiest: neighbour errors can merge classes (4/9, 3/8).
- c3: representation = centroid over the 9 one-pixel shifts, used as both training target and encode() output.

Thrown away: wide (256-d) latent targets through a 16-d bottleneck (round 1 analogue scored 0.819); conv encoder + EMA (0.821, below the MLP); patch-level latent prediction (keeps detail, which round 1 penalised); output rescaling for the probe (not a JEPA idea, untestable here).

Only the 3 s smoke test was run; nothing was scored. In the 3 s smoke run the c2 neighbour phase runs for about 2 s, so that branch is exercised only briefly.
