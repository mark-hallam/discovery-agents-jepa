# Referee refF on m79/R1

**Verdict: PASS.** No counterexample, proof correct, Coq faithful to what it says it covers (the deterministic core).

## What I tested (before reading the proof)
`attack.py` (output in `attack_output.txt`): 31,301 checks, 0 failures. All exact, no Monte Carlo: S of a discrete law in closed form, sphere average via E_u exp(-c<u,v>^2) = 1F1(1/2; d/2; -c|v|^2).
- Constants: tau, S(delta_0) and the 17-node tau_w = 1.62033763031 confirmed.
- (A): 20,000 random discrete laws (uncentred, Cauchy-scaled, lattice), Gaussians, 180 adversarial minimisations, 3,000 instances on other windows. Minimum slack is rounding level (-1e-15). Slope tends to -tau at 50 digits.
- (B), (C): 6,000 finite-state worlds (Markov, noisy permutation, cycle, independent, symmetric, identity), d from 1 to 64, best possible predictor E[f(x')|x], a quarter exactly on the threshold, plus 150 adversarial minimisations. No violation.
- (D): 1,500 instances 0.1% to 100% past the threshold. An explicit (f, g) with J < J_0 was found every time, including non-exchangeable chains with rho_s < rho_m.
- My first run raised 13 false alarms (independent pairs, d = 1) from a bug in my own script. Fixed and noted in the code.

`test_objections.py`: the author's witness D2 on a fixed non-symmetric chain (rho_m = 0.7, rho_s = 0.35) gives J < J_0 at 2% past the threshold and J >= J_0 exactly on it.

## Proof
Read line by line. First error: none. A2 algebra, A4/A5 dominated convergence, B1, D2 to D5 and E2 all hold.
Minor gaps:
- Measurability of u -> S_w is unstated (it is continuous).
- The title's "iff" needs the Corollary's qualifiers (d >= 2, mu not a point mass).
- For d = 1 with rho_s < rho_m only one direction is claimed. Weaker than necessary on my 3-cycle probe, but not wrong.

## Coq
Recompiled: PASS (standard real axioms plus coq-interval float axioms).
It proves: the pointwise inequality A2; 1 - cos x <= x^2/2; A1 and A2 for all two-point laws; (A) for N(0, s) with sharpness on that family; the algebra of B1; (B) and (C) with B2 and B3 as hypotheses; the final algebra of (D).
Not formalised: laws, integrals, conditional expectation, rho_m, the sphere average, tau's integral. The header says so. Coverage: core.
Fidelity note: `collapse_witness` assumes a C eps^4 remainder (fourth moments); the theorem needs only o(eps^2).
