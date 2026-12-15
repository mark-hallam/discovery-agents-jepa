# Referee refF report on m22/R2 (virial identity, coding-rate and moments-only JEPA)

## What I tested (attack.py, written from SETTING+STATEMENT only; 4582 checks, 0 failures; T3 = data-level gradients)
- T1: 40-digit mpmath finite-difference gradient of B -> L(f_B) at B=0 for 60 random PSD (E,K), d=1..7, singular K, K=0, mu/alpha/nu over 1e-3..1e3. Worst relative error 2e-24 against the gradients implied by (i),(ii).
- T2: exact sympy check of both gradients for d=2 (residual identically 0).
- T4: 576 genuine A-stationary points (minima and saddles, rank(K) 0..4) of f = A h, h = identity or tanh trunk, exchangeable and not, d<p, d=p, d>p: (i) to (v) all hold.
- T5: 3 jointly trained nonlinear stationary points (1 run did not converge, skipped).
- T6: collapse corollary at and above the exact threshold: 162 stationary points, all collapsed; control below threshold gives non-collapsed points at the predicted level.
- T7: r=1 direction, d=1 closed form at 50 digits (800 cases), psi monotonicity.

One false alarm: psi "not decreasing" at 50 digits was my own cancellation error; at 200 digits plus a symbolic derivative it is refuted.

## Proof
Steps 1 to 9 read line by line: no error. No external theorem is cited. Minor gaps only:
- Step 9 (Remark) silently needs E||h_phi||^2 finite (SETTING assumes only E||f||^2 finite).
- Scope, not error: the identity fails under weight decay on the output layer. scope_test.py: with lam = 0.05, ||E - claim||_F = 0.49 (cr), 0.072 (mo); the exact relation becomes E + lam A A^T = claim. The Remark excludes this; the title does not.

## Coq
Recompiled: PASS, standard axioms only. It proves, for real scalars e, k (d = 1): the derivative at t=0 of the rescaled loss, the stationarity iff, e < mu/2, the loss-value algebra, psi's derivative formula, k <= 1, and both level laws taken from the hypothesis e = 2k(1-r). So: the d = 1 case of (i),(ii) and the per-eigendirection scalar algebra of (iii) to (v). Not machine-checked: matrix calculus for general d, diagonalisation, E = 2K - C - C^T, strict monotonicity of psi, L_pred <= nu d/2, the Remark. R2.md discloses this, though "proves the theorem completely in d = 1" slightly overstates.

## Verdict: PASS
Statement true on every test, written proof correct up to trivial gaps, Coq faithful to its declared scalar scope.
