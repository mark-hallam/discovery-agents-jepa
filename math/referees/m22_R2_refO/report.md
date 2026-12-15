# Referee refO on m22/R2 (virial identity for coding-rate / moments-only JEPA)

## Numeric attack (attack.py, written from SETTING+STATEMENT only; log in run_log.txt)
424 tests, 0 counterexamples.
- 300 random empirical laws (d = 1..6, mu, alpha, nu in (0.01, 10)): central finite-difference gradient of B -> L(f_B) matches 2E - mu alpha K(I+alpha K)^{-1} and 2E + 4 nu K(K - I) to 1e-5 relative, so the "iff" in (i), (ii) is right in both directions.
- 120 linear JEPAs with a free output matrix A on exchangeable (symmetrised) data, minimised by BFGS to gradient < 1e-6: checked (i)/(ii), EK = KE, the L_pred and loss-value formulas, K <= I, L_pred <= nu d/2, and the level law (v) on every eigen-direction with kappa > 0. All held.
- psi monotone with psi(0) = 0 at extreme (mu, alpha). One apparent failure at 40 digits turned out to be a precision tie (a*k = 1e-24); it disappears at 150 digits.
- Sympy: identity in (iv) for L_mo.

## Proof
I checked steps 1 to 9 line by line and re-derived (i), (ii), (v) independently. I found no error. The matrix differentials, the "take B = Y^T" argument for the iff, the PSD argument for kappa <= 1, and the exchangeability identity u^T E u = 2 kappa (1 - r) (means equal, Var(u^T z') = kappa) are all correct. It cites no outside theorems. The Remark (step 9) is a correct chain-rule argument. It is not part of the numbered statement.

## Coq
The file has 11 theorems, no Admitted and only standard axioms. It is scalar (d = 1) real analysis. It proves:
- the derivative in t at 0 of the two scaled losses, and the iff algebra;
- e < mu/2;
- the loss-value identities;
- the derivative of psi (not its sign or strict monotonicity);
- k <= 1;
- the level-law algebra, given the scalar relation e = 2k(1 - r) as a hypothesis.

It does not cover general d (the matrix calculus and diagonalisation), the probabilistic step under exchangeability, L_pred <= nu d/2, or the Remark. The author says so honestly. The only wording that overstates it is "proves the theorem completely in d = 1", because exchangeability and r enter only as a hypothesis. Coverage is the deterministic core for d = 1.

## Verdict
PASS. The statement is true, the proof is correct and elementary, and the Coq file is faithful to what it says it covers (the scalar core).
