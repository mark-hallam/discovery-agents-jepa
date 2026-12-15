# Referee report: m22/R1 (refO)

**What I tested.** I wrote attack.py from the SETTING and STATEMENT alone, before reading the proof. It ran 559 checks and all passed:
- 60 random instances with n from 1 to 6, d <= n, condition numbers up to 1e3, and log-uniform mu and alpha. For each: the closed-form value is attained at W* and at U W*, BFGS with 8 restarts never goes below it, and the minimiser found has the claimed Cov(z) spectrum (b), the claimed error spectrum (e) and the claimed row space when there is a gap.
- The collapse threshold (c), tested at m_1 = tau exactly, just above and just below tau. At m = tau I used mpmath (150 digits) down to c = 1e-29 to confirm W = 0 is the strict optimum.
- Divergence to minus infinity when D is singular (d).
- Repeated eigenvalues m_i, so no gap.
- All the formulas of (f): m = 2(1 - rho), v_j, the active and collapse conditions, rho matching the CCA singular values, the isotropic PCA formulas and row space. A Monte Carlo check with non-Gaussian noise confirms D = 2N.
- n = 60, d = 40: the value is attained, and 50 random perturbations never go below it.

My first run had 35 failures. All were my own test errors: I had the threshold factor backwards, and mpmath precision was too low. Both are fixed, and the rerun is clean.

**Proof.** I checked every step and found no error.
- Step 2 (Ky Fan bound): the inequality signs are right.
- Step 3 (Abel summation): the signs and the equality condition (A_k = G_k wherever m_k < m_{k+1}) are right.
- Step 5 (scalar problem): the derivative, strict convexity and h(m) are right.
- Step 7 (every minimiser): equality term by term follows because each term is bounded below separately, and with the gap, A_r = tr G forces V q_i = 0 for i > r.
- Step 10 (error spectrum): the gradient 2WD - mu*alpha (I + alpha K)^{-1} W Sigma is right, and multiplying by W^T on the right gives tau (I + alpha K)^{-1} K, whose eigenvalues are m_j v_j.
- Step 11 (two-view model): right.

The only results cited are classical (Ky Fan and rearrangement inequalities), and the proof proves both of them in full itself.

**What Coq covers.** Only the scalar per-mode facts:
- the lower bound and the minimiser of m v - (mu/2) ln(1 + alpha v) in the active case;
- the water level is positive exactly when m < tau;
- nonnegativity and strict positivity in the collapsed case;
- unboundedness below at m = 0;
- the rearrangement inequality for n = 2 and n = 3.

Coq does not prove the uniqueness of the active minimiser, which is needed for (b). The written proof gets it from strict convexity. Coq also has no matrices, Ky Fan for general n, equality cases, or parts (e) and (f). The author's FORMALISED section says this accurately. I recompiled the file myself and got PASS with only standard axioms.

**Verdict: PASS.** I found no counterexample, the proof is complete and correct, and the Coq file is faithful to the limited scope it claims, which is the scalar core.
