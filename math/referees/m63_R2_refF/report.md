# Referee refF on m63/R2

**Numeric attack** (`attack.py`, written from the statement alone). 12,930 checks:
- (A): 640 random cases with n,d <= 6, lam from 0.02 to 0.995, eigenvalues generic, near theta, exactly at theta or above it, and W from 1e-3 to 30. Also mu = theta at 50 digits (gap O(eps^4) > 0) and BFGS minimisers.
- (B): 164 cases with d <= 12, using tiny, huge and rank-one C and C = 0. The smallest margin is 2.4e-14 > 0.
- (C): a grid over the eigenvalues, 12,036 direct W tests and Nelder-Mead runs.

68 flags, none real. 66 are W = diag(sqrt(c1), 1e-8), where the gap a*q of about 1e-16 is below double precision; at 40 digits the gap is (a - tau)q > 0 (`followup.py`). The other 2 are C(i) at eps = 0.1, which is not "small eps" (eps <= 0.01 works). Step 8 margin 3.65e-4, Step 9 margin 0.0245.

**Proof.** I checked every step. There is no error:
- Step 1: r >= p gives S_G' + c0 >= (1-p)(1-2^{-3/2}).
- Step 2: the cross terms vanish because Pi commutes with M, E_u s1 = t1/d, and strictness holds because s1 > 0 for almost every u.
- Steps 3 to 5: dominated differentiation is valid; the S_G'' formula, the convexity chord and (5b) are right.
- Steps 6 to 10: |We2|^2 >= lambda_min, the three cases are exhaustive, E sin^2 cos^2 = 1/8, and the existence argument holds.

Minor gaps: B is one-sided at c = 0; C(i) cites R1 needlessly.

**Coq.** It compiles using only standard axioms. It proves one-variable facts about h = S_G/sqrt(2pi):
- h' = dh, and dh >= -k0, strictly for s > 0;
- ddh >= kap on [0, 6/25], dh(q) >= -k0 + kap*q, dh >= 0 on [1, oo), ddh > 0 on [0, 1];
- the numeric windows for a >= 0.77, and Step 8 as a statement about real numbers.

It does not prove that ddh = dh', the integrated (5b) bound, any sphere average, or the matrix algebra, so (A), (B) and (C) themselves are not formalised. It covers the scalar core, and the FORMALISED section describes this accurately.

**Verdict: PASS.** No counterexample, the proof is correct up to minor gaps I can fill, and the Coq file is faithful to what it claims.
