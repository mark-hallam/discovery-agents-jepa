# Referee refF on m29/R1

**Numeric attack (attack.py, written from SETTING+STATEMENT only; output in attack_output.txt; 7665 checks).**
Constants and the match of (Q) with the lab code: confirmed. Item 1 identity and inequality: random finite nu with arbitrary phi in [0,1], (P) in closed form, (Q), (T), and slack minimisation over 2-3 atom laws (min -1e-15, rounding). Item 2: limit confirmed in mpmath for discrete laws and for Student t3 (heavy tail, error 1.02, 0.10, 0.010 for eps = 0.1, 0.01, 0.001). Items 3/4: d = 1,2,3, random and adversarial (W,b), singular Sigma, escape ratio, lam = lam* exactly. Item 5: d up to 1024, mu_1 = 0, lam in {0,1, lam*(1 +- 1e-6)}. No failures. (Early item-2 "failures" were my own rounding artefact, fixed.)

**First error: item 6, the "if" direction of "(W,b) is a global minimiser iff Wx+b = 0 a.s.", and PROOF Step 8 sentence "Conversely z = 0 a.s. gives L = lam S(0) = L(0,0)".** This ignores the prediction term: z = 0 does not force z' = Wx'+b = 0. Counterexample (objection_item6.py, exact): n = d = 1, x = 0, x' = +-1 w.p. 1/2, lam = 1/2, instance (P). Sigma = 0, D = 1, M = 1/2 PSD; (W,b) = (1,0) has Wx+b = 0 a.s., but L(1,0) = 0.7045 > L(0,0) = 0.2045. A second instance with Sigma nonzero but singular is in attack.py. The "only if" direction and the uniqueness clause for Sigma positive definite are correct (they use only "minimiser => z = 0").

**Proof, items 1-5:** checked line by line; correct. Dominating functions in Steps 4 and 6 are valid; Sylvester is applied with invertible Sigma^{1/2}.

**Coq** (recompiled: PASS, standard axioms only). Proves: 1 - cos x <= x^2/2; for finitely supported laws, 1 - |psi(t)|^2 <= t^2 Var; the pointwise identity of Step 2; S(Y) >= S(0) - c Var(Y) for any finite weighted node set with 0 <= phi <= 1 (this is item 1's inequality for instance (Q) and any batch's empirical law); the scalar threshold equivalence; a scalar assembly assuming L_pred >= mu V. No matrices, sphere average, limits, (P)/(T) or item 6. Faithful to its own FORMALISED description; covers the core inequality only.

**Verdict: PASS_NARROWED.** Items 1-5 and the true half of item 6 survive; the "if" direction of item 6 is false when Sigma is singular.
