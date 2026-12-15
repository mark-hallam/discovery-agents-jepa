# m17 notes

Area A asks what SIGReg forces when the world is k-dimensional. I first computed the Gaussian case: per direction the loss is h(s) = sqrt(2 pi)[(2s+1)^(-1/2) - 2(s+2)^(-1/2) + 3^(-1/2)] with s the projected variance, and numerics showed the best rank-k Gaussian has equal eigenvalues near, but not equal to, d/k. I could not prove equal eigenvalues (h is not convex), and the exact lambda* has no clean form.

The assumption everyone makes is that the embedding stays Gaussian. Dropping it changes the problem: population SIGReg is a weighted L2 distance between characteristic functions, so it is a convex quadratic in the law. On a k-dim subspace the problem then reduces to a pointwise least-squares projection, which gives the minimiser's characteristic function in closed form. The tool from another field is infinite divisibility theory: the projection is a genuine characteristic function because beta-prime laws are generalized gamma convolutions, hence self-decomposable (Bondesson). That gives a non-Gaussian, heavy-tailed variance mixture and an exact floor.

Dropped ideas: Carlson/AGM closed form for Gaussian SIGReg (formula only); equal-eigenvalue optimality among Gaussians (unproved); lambda* > 1 (weak); lambda* = d/k (false); symmetry breaking (false); MMD kernel 1F1 form (known); space-filling nonlinear encoders (trivial); large-d asymptotics (no closed form); strict affine bound (kept non-strict only).

Weakest point: existence of the minimiser cites two classical theorems instead of proving them; the check script tests complete monotonicity numerically. One early "violation" of the floor was a quadrature artefact and vanished with exact 2F1 evaluation.
