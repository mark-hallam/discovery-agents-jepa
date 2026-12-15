# Referee refF on m13/R2

**Numeric attack (attack.py, written from SETTING+STATEMENT only; log in attack_out.txt).** 13073 checks, 0 failures after tolerance fixes. Covered: Q_P's Kronecker form vs an explicit skewed discrete distribution with non-symmetric K; item 1 on 1500 random instances (||K||=1, K=0, K=+-I, cond(Sigma)=1e8, singular P) plus adversarial minimisation of each slack (min -8e-13, roundoff); item 2 with theta 1e-3..30% either side of kappa(P0), mpmath descent rays; (0, sO) at s^2 just above theta/gamma - 1; item 3 at 1 - rho^2 = theta/(1+1e-9); item 4 at, above and below 2(1 - rho_1) with BFGS; the explicit instance by grid and mpmath.

My first run flagged "descents" near (0, P0) at fixed radius 1e-2. Refuted as a counterexample: every such point had kappa(P) <= theta (the neighbourhood in item 2 only has to exist; it shrinks with the margin).

**Proof.** Checked line by line; no error. Step 3 (J - gamma I PSD via 2|a||b| <= 1), Step 4 (Kronecker form; Weyl continuity, a real and correctly used result), Step 6 (log(1+y) >= y - y^2/2, sum m_i^2 <= 1), Step 8 (q^T K q = rho needs K symmetric, which is assumed), Step 9 (tr(DG) >= lambda_min(D) tr G, G PSD) are all correct. Item 2 is strict: kappa(P0) = theta is left open, as stated. Minor: "WHY IT MATTERS" says "every data distribution", the statement correctly needs ||K|| < 1.

**Coq.** Compiles (rechecked myself), standard axioms only. It proves the n = d = 1 case: F_B >= 0 when q(p) >= mu alpha/2; an explicit delta-neighbourhood making (0, p0) a local minimiser; F_B < 0 for small w != 0 when q(p) < mu alpha/2 (items 2-necessity, 3, 4); scalar kappa bound; VICReg analogues pointwise; Step 2 as trivial arithmetic with the matrix inequalities as hypotheses. Fidelity: faithful definitions. Gaps: no matrix-level content (Steps 3, 4, 6, 8, 9 not formalised); for F_V only the pointwise bound, no neighbourhood version (easy); item 4 proved as two branches, not a literal iff. The FORMALISED section's "every item in full" is slightly overstated for F_V.

**Verdict: PASS.** No counterexample, the proof is correct as written, and the Coq file faithfully proves the scalar special case it says it covers.
