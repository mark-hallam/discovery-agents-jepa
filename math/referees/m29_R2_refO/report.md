# Referee refO on m29/R2

**Numeric attack (attack.py, attack_c_hp.py; 44,778 + 280 tests).** Written from the statement only.
- (a) closed form vs brute-force numerical integration of EP_N over every batch of small discrete laws (N=1..3): max error 3e-14. Second form N S(Y) + sqrt(2pi)(1 - E e^{-V^2/2}) matches to 1e-15; T_N(0) matches.
- (b) 20,000 random laws: min T_1(Y)-T_1(0) = 3e-11 >= 0.
- (c) random and Nelder-Mead adversarial k-point laws, N = 2..10^5. attack.py (double precision, raw closed form) reported small negative values of gap/Var; re-evaluating optimised points at 60 digits (attack_c_hp.py) gives min gap/Var >= +4e-19, only as Var -> 0. The negatives were floating cancellation, my objection is refuted. Sharpness limit at eps=1e-12, 50 digits, N=1,2,7: matches -c_N Var to 15 digits (and +sqrt(pi)/2 Var for N=1). c_N = N c_P - sqrt(2pi) checked.
- (d) 300 random affine instances (n,d <= 3, N=2..5): bound L_N(W,b)-L_N(0,0) >= tr(W M W^T) never violated (with the sample average of u u^T used for finite u sets). Threshold: at 1.02 lam* a descent direction exists, at 0.98 lam* none along the bottom eigenvector: 0 mismatches in 100 checks.

**Proof.** Read line by line; I re-derived Steps 1, 2, 4, 5, 6, 7, 8 independently. Step 4 (K(Y) = pi^{-1/2} int |1-psi|^2 e^{-t^2} >= 0, zero iff Y=0) is correct. The Step 5 split and the Step 6 identity are correct (Step 6 also Coq). Equality and sharpness (dominated convergence with V^2/2, Y^2/4) are correct. In Step 8 the uniform bound justifies dominated convergence over u. The threshold algebra is correct for Sigma PD. No first error. Minor: the R1 Coq lemma cited for the threshold is not part of this file, but the algebra is one line and I checked it. No external theorem is relied on beyond standard Gaussian integrals and Fubini for bounded integrands.

**Coq.** I recompiled it: PASS, standard axioms only, no Admitted. It proves, over the reals: h(2x)-2h(x)=(e^{-x}-1)^2; the exact kernel identity; g_N(v) >= -(c_N/2)v^2 for real N>=2; c_N>0; 1-e^{-y^2/4} >= 0 with zero only at 0; and the scalar assembly step (numbers EgV, EV2, K, Delta with the stated relations give Delta >= -c_N VarY). Definitions match R2.md. This is the deterministic core of (b),(c). The Gaussian integrals, expectations, K>=0, the limits, the equality cases and (d) are not formalised. The author says the same.

**Verdict: PASS.** All four parts are true on every test. The proof is complete and the Coq description is accurate.
