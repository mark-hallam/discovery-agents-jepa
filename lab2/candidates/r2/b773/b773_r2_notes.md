# b773 round 2 notes

All three build on the best round-1 recipe (b180_c1, 0.844): masked context views predict an EMA teacher's embedding of the clean image, time-based cosine LR, vectorised views. Each changes one different axis.

- c1 (predictor): predictor is conditioned on the context's shift and patch-keep map. The probed encoder then need not be shift/mask invariant and can keep fine spatial detail, which PCA exploits.
- c2 (views): digit-specific nuisances (sub-pixel affine, stroke thickness, contrast, noise) with milder masking, so invariance targets handwriting variation rather than big missing chunks.
- c3 (regularizer): SIGReg replaced by a whitening-only VICReg-style variance/covariance term. The probe standardises features anyway, and Gaussian marginals fight the ~10-cluster structure. Short smoke-scale check: no collapse, all dims std ~1.

Discarded: neighbour-target mining (scored ~0.82 in r1 across three agents); wider projector heads (r1 evidence negative); encoding with the EMA teacher (my r1 c2, 0.831, below student); input BatchNorm or linear skip path (too close to a fitted linear projection in spirit, small expected gain); lowering SIGReg weight (one-knob tweak, c3 tests the hypothesis more cleanly).
