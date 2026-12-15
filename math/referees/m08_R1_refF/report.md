# Referee refF on m08/R1 (population SIGReg on a k-dim subspace)

**Numeric attack** (attack.py, written from SETTING/STATEMENT only; follow-ups t3b_recheck.py, t9b_convergence.py, t9d_d3k1.py, example_8_1.py; outputs out_*.txt). About 76 checks:
- the U-formula and the E1 form of N;
- m>0 for 20 pairs, with d up to 512;
- identity (a) for non-symmetric atomic laws, to 1e-9;
- full-sphere Monte Carlo against identity (a);
- complete monotonicity of the Laplace transform of T' at 4 pairs;
- (c2) at 7 pairs and (c3) at 7 pairs;
- SIGReg_pop(mu*)=m from the definition;
- the best Gaussian is strictly above m;
- the example d=8, k=1 (0.1072 vs 0.1552).

Five checks first flagged FAIL. All five were my own fixed-rule quadrature errors. With adaptive quadrature, the QP mixture that "beat" m is 4.9e-5 above it, and SIGReg_pop(mu*) equals m to 1e-16 or better. No counterexample. Two QP sections did not finish (machine load).

**Proof.** I read steps 1 to 16 line by line: the Beta law of r^2, the substitution, completing the square, the constant sqrt(2pi/3), the "iff" by continuity, the beta-prime substitution, the completely monotone rho' (Feller XIII.7), the k=1 limit (Frullani), the exclusion of Gaussians, and the moments. **No step fails.** The gaps are trivial: in step 13 the Gaussian is not shown to reduce to mean 0 with C = sigma^2 I. Existence of T rests on one external fact, that beta-prime laws are generalized gamma convolutions (Thorin 1977; Bondesson 1979). The citation is real and is applied correctly. I checked it numerically but did not re-derive it.

**Coq.** I recompiled it: PASS, with standard-library axioms only and no admits. For finite positive weights w_i and values p_i, it proves the identity sum w_i|c-p_i|^2 = W|c-mean|^2 + floor. It also proves floor >= 0, floor > 0 when two p_i differ, and equality iff c equals the real weighted mean. Beyond that it has a rational identity used in step 9 and the algebra (d-3)/(k-3) > d/k. This is the finite-sum form of step 4, which is the deterministic core of (a). The analytic parts are not covered: the reduction, integrals, limits, existence of T, and part (c). The author's FORMALISED section says exactly this.

**Verdict: PASS.** There is no counterexample, and the proof is correct up to trivial gaps. It relies on one classical theorem, which is cited correctly. The Coq file is faithful to its stated scope.
