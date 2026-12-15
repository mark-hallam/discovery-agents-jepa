# Referee refF report on m88/R1 (linear JEPA + coding-rate / moments-only: exact minimisers)

## What I tested
attack.py, written from SETTING and STATEMENT only: 4680 checks, 0 failures. Objectives coded directly in (P, W, Sigma, C), checked against exact expectations over a finite-support non-Gaussian law.
- (A1)-(A3), (B1)-(B3): about 250 instances, n = 1..20, d = 1..n, both regularisers, symmetric and non-symmetric C; multi-start L-BFGS never went below the claimed value (tolerance 1e-8) and reached it; every converged global minimiser had the claimed spectrum, rank and row space.
- Edge cases: c_j = tau exactly, ties rho_d = rho_{d+1}, |rho| ties of mixed sign, rho near +-1, cond(Sigma) = 300, all modes collapsed, nilpotent/rotation/cyclic R (R_s = 0).
- (C): 50-digit arithmetic plus differential evolution; only the claimed minimisers appear.
- (D): 12 instances.
- Non-symmetric (B1): best found minus bound ranges from -8e-15 to 1.18, so the bound holds and can be strict (Step 9).

extra_tests.py (20300 checks, 0 failures): facts the proof uses without proof.

## Proof
Steps 1 to 11 read line by line. First error: none. Minor gaps:
- SETTING 2 (joint PD iff ||R|| < 1) asserted without proof (Schur complement).
- Step 7 uses sigma_j(Q R Q^T) <= sigma_j(R) without citation (standard).
- Steps 5 and 8 need per-mode uniqueness in the inactive regime and for moments-only; Step 1 proves it on paper.

## Coq
Recompiled my copy: PASS, standard axioms only. It proves real-scalar facts: for c g - (mu/2) ln(1 + alpha g) on g >= 0, the lower bound phi, attainment at gstar, uniqueness when c < mu alpha/2, and f >= 0 = f(0) when c >= mu alpha/2; the moments-only lower bounds and value; g(p^2 - 2 p rho + 1) >= g(1 - rho^2); 1 - rho^2 <= 2(1 - rho); a two-mode rearrangement inequality; the scalar identities of (D); the arithmetic of (C).
No matrix statement (A), (B) is formalised. Ky Fan, the n-dimensional trace inequality, the singular-value contraction and all equality cases rest on the written proof. R1.md discloses this. Overstatements: "Step 1 in full" (uniqueness at c >= tau and for moments-only is not in Coq), and example_three_way checks numbers, not "exactly these minimisers".

## Verdict: PASS
No counterexample in about 25000 checks, the written proof is correct up to routine gaps, and the Coq file is faithful to its declared scalar scope.
