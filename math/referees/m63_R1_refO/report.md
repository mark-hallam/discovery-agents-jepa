# Referee report: m63/R1 (refO)

## Numeric attack (from SETTING+STATEMENT only)
`attack.py` (6228 checks) and `attack_threshold_mp.py` (200 checks, 60 digits); output in `attack_output.txt`.
- S computed two ways, by direct quadrature of the characteristic-function integral and by my own kernel form. They agree to 1e-8. S(delta_0) = S0.
- (b) scalar: mean-zero discrete laws with Cauchy-scaled atoms, scales 1e-4 to 100, skewed 2-point laws, mpmath. No violation. The margin is about 2.35 eps^4.
- (b) matrix form and (c) at, below and just under lam*_id; (e) with the optimal least-squares P at lam*_lin; d in {1, 2, 3, 5}. The sphere average uses +/- orthonormal bases, so E uu^T = I/d exactly; plain Monte Carlo over u gave spurious failures. Two 1e-17-sized "failures" at the exact threshold are roundoff: the 60-digit test at lam* along v* has a positive margin of order w^4.
- (d) and (f), including negative rho: there is descent below lam S0, and the eps^2 coefficient matches the bracket within 2%.

No counterexample.

## Proof
Every step checked, no error found. This covers:
- the Gaussian integrals;
- the Step 3 tangent bound;
- Step 4 integrability (|y(1 - e^{-y^2/2})| <= |y|);
- the identity phi(2q) - 2 phi(q) = (1 - e^{-q})^2;
- strictness in Step 7;
- the remainder bound in Step 10;
- completing the square in Step 11, which I re-expanded;
- whitening in Step 12.

Minor issues:
- The Corollary does not say which mu it means. It holds for mu_id and for mu_lin, each in its own setting.
- When mu_id = 0, lam* = 0 lies outside (0,1), so "largest lam" is vacuous wording.

No external citation is used.

## Coq
The file recompiled with standard axioms only. It proves:
1. a pointwise kernel minorant inequality;
2. inequality (b) for every finitely supported centred law, with S taken in kernel form;
3. the real algebra of the final, non-strict step of (c) and (e).

It does not cover:
- Step 1 (deriving the kernel form);
- laws that are not finitely supported;
- the average over the sphere;
- strictness and uniqueness;
- the Rayleigh and least-squares bounds;
- parts (d) and (f).

The author states all of this. Coverage: core.

## Verdict
**PASS.** No counterexample, a correct proof with two cosmetic gaps, and a Coq file faithful to the core it claims.
