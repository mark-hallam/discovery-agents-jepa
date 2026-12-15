# Referee report: m51/R2 (refO)

**Tests (attack.py, written from SETTING+STATEMENT only; output in attack_output.txt).**
- Own closed form S(v) for <u,z> ~ N(0,v), validated against direct quadrature of the defining integral at v in {0,1e-8,...,1e4} (errors <= 7e-16).
- (i): 400 random instances, n,d in {1,2,3}, Sigma PD, Delta random PSD (30% rank one, so mu=0 directions occur), W scaled 1e-3..3 (near-collapse), every 5th instance exactly at a*mu = b*kappa/d, t in {1e-3,0.1,0.5,1}: 1600 checks, 0 violations. Spherical averages exact for d=1, 240-point trapezoid for d=2, Gauss-Legendre x trapezoid for d=3. Ten float gaps of size ~-5e-16 (relative to L ~ 1) at near-tight, tiny-W, d=1 cases; worst_case.py lists them and mp_recheck.py at 50 digits shows they are roundoff (min slope margin +3.8e-8 > 0).
- Sharpness: (S(0)-S(v))/v -> kappa as v -> 0 (1.62040 vs 1.62040), so the constant cannot be improved.
- (ii)/(iii): Nelder-Mead local minimisation on 10 instances, n=2, d in {1,2}: every supra-threshold direction had |W Sigma p_i| = 0.0 at the found minimiser.

**Proof.** Checked line by line; I derived steps 1 and 3 independently before reading and got the same identities (W_t Sigma W_t^T = C - r cc^T, L_pred drop r mu |c|^2). Step 2: A > 2, ga <= sqrt2 al, de <= sqrt2 be, G <= 2sqrt2 A, and the final factorisation (1-cc)(1-2X) are all correct. Step 4: strictness from <u,c> != 0 for a.e. u is fine. Step 5: W_t -> W along a segment, so local minimality fails. Step 6: P^T Sigma P = I gives Sigma P P^T = I. No citations used. Minor unwritten items: E_u <u,c>^2 = |c|^2/d, measurability/finiteness of the u-average. First error: none.

**Coq.** Compiles with standard axioms only. `sigreg_gauss_slope(_weak)`: for real 0 <= w < v (resp. <=), st(v) - st(w) > -(1 - 1/(2 sqrt2))(v - w), with st exactly the closed form of step 1 divided by sqrt(2 pi). This is the one non-trivial analytic estimate (step 2). `drop_direction_assembly` is pure arithmetic: given Lp - Lp' = r mu c2 and Sg - Sg' >= -kappa r c2/d (as hypotheses, kappa a free variable), it concludes (i) and strict decrease at/above threshold. Not formalised: Gaussian integral, matrix identities, sphere average, limit/topology and linear algebra of (ii)/(iii). The FORMALISED section states this honestly. Covers: core.

**Verdict: PASS.** No counterexample; proof correct with only routine omissions; Coq faithful to what it claims.
