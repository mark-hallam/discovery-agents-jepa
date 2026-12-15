# m13 notes (Area D)

I started from the seed question and solved it exactly: whiten, reduce the prediction loss to a trace against 2(I - K_s), apply Ky Fan plus Abel summation, then a one-mode log problem. This gives R1 Part A (top canonical-correlation directions, reverse water-filling variances, exact rank threshold). Since "linear SSL = CCA" and coding-rate water-filling are both known, I added what looked less expected: the learned-predictor case (cost 1 - rho^2, anti-correlated features, rank never smaller) and a rotation-world counterexample showing the symmetric-cross-moment hypothesis is needed.

R2 came from a failed check: joint BFGS over (W, P) kept stopping above my closed form in Part B. The cause is real: with a predictor, collapsed coordinates are local minima when the predictor entry is bad enough. I proved the total-collapse version with a sharp threshold and an explicit bound, plus the contrast with the identity predictor.

Dropped or not claimed:
- VICReg-type closed-form optimum: known in substance.
- Probe minimax optimality of the CCA subspace: known (reduced-rank regression, Kakade and Foster).
- "All local minima of F_A are global": believed, not proved.
- General non-symmetric predictor closed form: none found; naive form is false (Part C).
- Uniqueness of the subspace in Part B: not proved.
- Partial-collapse local minima and gradient-flow basins: observed numerically only.

Novelty risk: R1 Part A may be judged a corollary of known results; R2's threshold may overlap with "Drive vs Decay", which I could not read.
