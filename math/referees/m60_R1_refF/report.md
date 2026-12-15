# Referee refF report on m60/R1

**Verdict: PASS.**

## What I tested (before reading the proof)
`attack.py` (10308 checks, 0 failures; `python3 -I`):
- (i) SIGReg_pop from its integral definition (mpmath quadrature, 40 digits) against sqrt(2 pi) Sig at 35 points, including large and tiny (m,h): max error 9e-41. L_pred = 4 p h^2 by enumeration.
- Threshold equivalence on 4000 (p, lambda), many within 1e-14 of lambda_c.
- (ii)/(iii) global minimisation over all (m,h): 1801 x 1801 grid on [-9,9]^2, random-start BFGS and an analytic tail bound, for 22 gammas (0, both sides of gamma_c, exactly gamma_c, up to 100), plus 40 end-to-end (p, lambda) runs. Minimiser always (0, +-hhat) or (0,0).
- Root count on (0,1]; (iv) strict monotonicity on 2000 gammas, limit 0 at gamma_c, value 0.0268543152 at gamma = 0.

`test_lemmas.py` (9028 checks, 0 failures): Lemma A, Lemma B, Step 7/8/9 inequalities and constants, strictness at gamma = gamma_c.

## Proof
No error found. The delicate step is the reduction to m = 0: for fixed h > sqrt 2 the best bias is NOT m = 0 (h = 2: argmax m = +-1.915, T = 1.0199 against T(0,2) = 0.7358). The proof handles this correctly with Lemma B (T <= 2 e^(-1/2) for h^2 >= 2; grid sup 1.21306 at (0, sqrt 2)) and the Step 9 margin 0.8578 < 1.0666, both verified. Minor gaps only: Gaussian integrals quoted as standard (true); "Var tends to 0" uses continuity of the inverse of rho without saying so.

## Coq
Recompiled a copy: PASS, standard axioms only. With Sig taken as a definition (it matches the statement), Coq proves, on the slice m = 0 only: if gamma >= 0 and h0 is stationary then J(0,h0) <= J(0,h), strictly unless h^2 = h0^2; if gamma >= 1 - sqrt2/4 then h = 0 is the strict slice minimiser; for gamma = 0, h^2 = (6/7) ln 2 minimises, with value 1/2 + 1/sqrt3 - (7/8) 2^(2/7).
Not in Coq: the integrals (i); the reduction from general bias m (Lemmas A, B, Step 9), which is what gives "over all encoders"; existence and uniqueness of xhat; monotonicity (iv); the lambda threshold algebra; positivity of the minimum. R1.md states this scope honestly. Coverage: core.

## Reason
No counterexample in about 19000 checks; written proof correct with minor gaps; Coq faithful to its declared scope.
