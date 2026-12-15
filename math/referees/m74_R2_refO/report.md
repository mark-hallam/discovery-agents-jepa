# Referee refO on m74/R2 (exact population SIGReg of whitened two-class Gaussian embedding)

## Numeric attack (attack.py, tinyx.py, check_ii.py; written from SETTING+STATEMENT only)
- (i): direct quadrature of S(u) = int (cos(bt)e^{-(1-b^2)t^2/2} - e^{-t^2/2})^2 e^{-t^2/2} dt vs sqrt(2pi)F(b^2) at 10 values of beta incl. 0, 1e-3, 0.999999, 1: agreement to 1e-25 (40 digits). The reduction psi_u(t) = cos(bt)e^{-(1-b^2)t^2/2} was checked by simulation (d=5, 4e5 samples, 15 (u,t) pairs, error < 0.01).
- (ii): direct sphere average of S(u) for d=2 (angle integral) and d=3 (u_1 ~ U[-1,1]) equals the Beta-law formula to ~1e-14 relative, a in {0.6, 1}. F > 0 on a 500-point grid of (0,1].
- M recomputed: 4.12527688490216 (matches 4.12528).
- (iii): sup over x in (0,1] of |sqrt(2pi)F(x) - c x^4|/x^5 is 0.0963 (at 200 digits; limit at x->0 is 0.020844 = next Taylor coefficient), far below M. The apparent violations at x <= 1e-9 in attack.py are catastrophic cancellation at 40 digits, removed at 200 digits (tinyx.py). Taylor coefficients of sqrt(2pi)F: 0,0,0,0,c, so the x^4 leading term is exact.
- (iii)-(iv) on d in {1,2,3,4,7,16,64,256,1000}, a in {1e-3,...,1}: all bounds hold. d^4 W_d(1): 0.109, 0.382, ..., 1.3712 at d=1000 -> 1.36792. Conjectured monotonicity holds on a grid for d=4.
- 2698 tests, no counterexample.

## Proof
Checked line by line: psi_u (step 1), the three Gaussian cosine integrals (step 2), (*) and positivity (step 3), a_1 = 0, a_2 = -1/12, |a_m| <= A_m, Theta's series (step 4), b^{2m} <= b^6 (step 5), the algebra of step 6, the N(0,1/3) 8th moment 105/81 and 105/11664 = 35/3888 (step 7), sphere moments (step 8), (d-12)(d+2)(d+4)(d+6) = d^4-100d^2-480d-576 (step 9). First error: none. Minor: M's value is from quadrature (statement correctly defines M as the integral); "global minimum" is within this model family.

## Coq
Faithful, standard axioms only. Proves: F(0)=0; 0.109 < sqrt(2pi)F(1) < 0.110; the purely real-algebra pointwise inequality of step 6 given abstract hypotheses on h, th, Th; the moment sandwich; (iii) implies (iv) for real d >= 1; and 105*35/3888 = (35/36)^2. It does NOT prove (i), (ii), positivity for a in (0,1), or (iii) (no integrals, series or sphere averages). Coverage: peripheral arithmetic plus the implication (iii)=>(iv).

## Verdict
PASS. Statement true on every test, proof correct and complete at the level of a written argument; Coq accurately describes its limited scope.
