# m42 notes

Area A. I first computed population SIGReg for a Gaussian N(0,C): sqrt(2 pi) E_u h(u^T C u), h(v) = (1+2v)^(-1/2) - 2(2+v)^(-1/2) + 3^(-1/2). Then I questioned the assumption inside the seed questions: that the answer for a k-dimensional world is a Gaussian. SIGReg is a convex quadratic functional of the law, so after the substitution s = r t (r = length of the projected slice) it can be minimised pointwise in the characteristic function. That gives an exact floor L*(k,d) and a candidate optimum phi*. The borrowed tool is self-decomposability (Levy class L, generalised gamma convolutions): phi* is a genuine characteristic function because 1/Beta - 1 is self-decomposable, and the optimum is a Gaussian scale mixture with an atom 2^(-(d-k)/2) at the standard Gaussian and infinite variance for k = 2, 3.

Dropped ideas:
- Gaussian SIGReg via Carlson R_F (d = 3) and AGM (d = 2): true, classical Dirichlet average, low value.
- 2F1 form for isotropic rank-k Gaussians: true, subsumed.
- Equal eigenvalues optimal among rank-k Gaussians: h not convex, could not prove.
- Best Gaussian variance versus d/k: numerical only.
- Rank deficiency nearly invisible at large d: heuristic only.
- Polya-criterion proof for k = 1: could not prove; conjecture.
- Volterra-equation positivity of the mixing law: forcing term changes sign.

One result only. Part (c) relies on a cited classical theorem I did not re-prove.
