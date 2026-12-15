# m08 notes (Area A)

Started from the seed: the closed form of population SIGReg for Gaussians (1-D formula, and a 2F1 expression for C = lam P_k). Both are elementary and likely known, so they serve only as cross-checks.

The useful move was to drop the Gaussian assumption: SIGReg is a convex quadratic in the characteristic function, and on a k-dim subspace every direction sees the same cf at a random radius r = |P_V u|. Pointwise minimisation gives Psi* = N(s)/N(s/sqrt2). Psi* is a genuine cf because the beta-prime law is a generalized gamma convolution (Bondesson 1979), which makes Psi* a Gaussian scale mixture. That gives the exact floor, uniqueness, non-Gaussianity, covariance (d-3)/(k-3) and infinite variance for k <= 3.

Dropped ideas:
- Gaussian 1-D closed form as a result: elementary, probably known.
- Unique minimiser lam* of the rank-k isotropic Gaussian: needs total-positivity argument that fails for d-k = 1; not finished.
- "lam* < d/k (trace below d)": false numerically (d=16, k=2 gives lam* = 8.44 > 8).
- Symmetry breaking (unequal eigenvalues): numerics found none; no proof either way.
- Carlson R_F / AGM forms for d = 3, 2: restatements, low value.
- d -> infinity limit (Bessel-K ratio; k = 2 looks exactly Cauchy): heuristic only, not proved, not claimed.

Weakest point: part (b) relies on two cited classical theorems, checked numerically but not formalised.
