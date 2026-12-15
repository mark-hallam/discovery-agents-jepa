# Referee report: m47/R1 (refF)

**Numeric attack** (attack.py, written from the statement only; attack_out_A.txt, 2005 checks):
- (A): S and R_N matched 30-digit quadrature and exact enumeration of batch compositions (max error 2e-30). Monte Carlo and L_pred also matched.
- (B): 310 parameter sets, each searched over a 361x361 grid with Nelder-Mead from 7 starts, plus far-field probes, per-dl slices and threshold probes.
- (C) for N = 2 to 10^6 and infinity; (D) on both sides of lam_c.
- No counterexample. The 51 flags were knife-edge artifacts: roots x* near 1 that the grid missed, and differences of about 1e-32 at 30 digits. triage.py clears every one at 80 digits.

**Proof:** correct, first error none.
- Step 4 (variance identity, Fubini) is fine.
- Step 7: the exponent identity and its equality case hold.
- Step 8's reduction is valid and its margin is real: min(J - J(0,0)) on the far region is 0.164, against the proven bound of 0.076.
- Step 9: the convexity in x = e^{-v/4}, the identity x h' = 2√π ν r - 16c, the uniqueness of the root and the bound chain all hold.
- Step 10 and (D) are correct.

**What Coq proves** (recompiled: PASS, standard axioms only). With J *defined* as the closed form of (A):
- a stationary v0 gives Jsym(v0) ≤ J(α, β) for all pairs;
- under the collapse condition, J(0,0) ≤ J everywhere;
- Jsym((6/7) ln 2) is a lower bound of J at c = 0, k = 1;
- the slope of Jsym at 0.

So it covers the non-strict minimality core. Not covered: the integrals in (A), existence of the root, uniqueness and "exactly two", and the bound chain. The FORMALISED section discloses this.

Caveat: global_min_all_encoders lacks v0 ≥ 0, so it does not show the bound is attained. At c = ν = k = 1, v0 = -0.342 and Jsym(v0) = -0.045 < min J = 0.409. The written proof supplies v* ≥ 0.

**Verdict: PASS.** The statement survives the attack, the proof is complete, and the Coq file is faithful to what it claims.
