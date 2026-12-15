# Referee refF on m17/R1

**Numeric attack** (attack.py from the statement only; logs out_*.txt; 233 checks)
- Tricomi and Beta forms of ell, psi*, D agree to 1e-10.
- Pythagoras (i): S(mu) taken straight from its definition matches S* + the weighted distance to 1e-12. Laws: Gaussians, point masses, two-point laws, anisotropic Gaussians (Monte Carlo over u); 12 (k,d) pairs.
- psi* behaves as a characteristic function for the (k,d) pairs I could compute (k <= 3): R = ell(x)/ell(x/2) is completely monotone, the Bochner matrices are PSD, the inverse Laplace density is >= 0, and R tends to 2^-b.
- Floor: QP over Gaussian scale mixtures and over arbitrary discrete laws on a line never goes below S*. It reaches S* within 1e-10 for k >= 2.
- Shifted Gaussians on m+V (iv): nothing below S*.
- (iii): 2(1-psi*(s))/s^2 tends to (d-3)/(k-3) for k >= 4 and diverges for k <= 3.
- Alarm: with scales up to 1e16, the k=1 QP came out 6e-10 and 4e-9 below S*. An exact 30-digit re-evaluation (hyp2f1) gives +8e-10 and +2e-9. It was rounding noise.
- Not run: the k >= 4 Bochner and monotonicity checks (mpmath hyperu breaks inside mp.diff), and the nested-quadrature value of S(mu*) (stopped on time).
- **No counterexample.**

**Proof.** I checked every step and found no failing step. I redid the substitution s = t sqrt(B), the beta-prime change of variables, int Q, the least-squares and phase floors, the Gaussian-exclusion induction, E[Y] = b/(a-1) and the k=1 bounds. The only external input is step 8: beta-prime laws are GGC, and GGC laws are self-decomposable. Both are standard. I did not check the exact theorem locations. The "HCM implies GGC" form fits Bondesson 1992 better than the 1979 paper cited.

**Coq** (recompiled, PASS, standard axioms only). For finite weights w_i > 0 and complex targets c_i: sum w_i|z - c_i|^2 = floor + (sum w)|z - mean|^2, the floor bound, and uniqueness of the minimiser. Unit phases on non-negative real targets can only raise the floor. It also proves the field identities 1 + b/(a-1) = (d-3)/(k-3) > d/k. This is the pointwise algebraic core of (i) and (iv), honestly labelled. It has no measure theory, nothing on (ii), non-Gaussianity or moments.

**Verdict: PASS.** No counterexample. The proof is correct, relying only on standard GGC theory. The Coq file matches what it says it covers.
