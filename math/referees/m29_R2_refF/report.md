# Referee refF on m29/R2

**Numeric attack** (`attack.py`, written from SETTING and STATEMENT only; log `attack_out.txt`): 88,480 checks, 0 counterexamples.
- (a): exact batch averages over discrete laws (N = 1..4) against quadrature of the definition agree to 5e-15. Gaussian Monte Carlo also agrees.
- (b): 2000 random laws, all positive.
- (c): optimised 2-6 atom laws (N = 2 up to 1e6), two-point grids, Gaussian and uniform families. The smallest normalised gap was 0.376 > 0. The inequality is strict at tiny Y (60 digits). The sharpness limit matches to 12 digits, also for Student-t3.
- (d): 240 affine instances, including singular Sigma and D. The inequality always held. Nothing fell below L0 when M_N is PSD, and there was always descent when it is not. The threshold is exact in 50 digits.
- Early flags came from rounding in my own harness (`inspect_worst.py`).

**Proof.** I checked Steps 1-8 line by line: the decomposition, the kernel identity, c_N = N c_P - sqrt(2 pi), dominated convergence, and the threshold algebra. The threshold step cites R1.v, but that algebra is elementary and I checked it directly.

**First error (statement, minor):** (b) says "for lam > 0 equality holds iff z = 0 a.s." This fails for lam in (0,1) when z' is not 0. Take x = 0, x' = +-1, W = 1, b = 0, lam = 1/2. Then z = 0 a.s., but the loss is 0.7045, above lam T_1(0) = 0.2045. Step 3 silently takes z' = 0. The correct condition is z = z' = 0 a.s. (or z = 0 a.s. when lam = 1). The collapse conclusion survives.

**Coq** (compiles, standard axioms only). Proved for real numbers: the h-doubling identity; the exact kernel identity; g_N(v) >= -(c_N/2) v^2 and c_N > 0 for N >= 2; the N = 1 integrand is >= 0 and vanishes only at 0; and an arithmetic assembly from hypothesised expectation facts. It is faithful and honestly described, and covers the deterministic core of (b) and (c). Not formalised: (a), the expectations, K >= 0, the equality cases, sharpness, and all of (d).

**Verdict: PASS_NARROWED.** Everything holds except the literal equality clause of (b), which needs z' = 0 a.s. as well (or lam = 1).
