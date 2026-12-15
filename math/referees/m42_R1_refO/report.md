# Referee report: m42/R1 (refO)

**Tested (attack.py, attack2.py, attack3.py; 87 checks, written from the statement before reading the proof).**
- Tricomi closed form of M against direct Beta quadrature, 7 (k,d) pairs x 3 points, plus scipy vs mpmath: all agree to 1e-9.
- Decomposition (a): computed S(mu) directly by sphere quadrature in R^d (no slice reduction) for (k,d) = (1,2), (1,3), (2,3) and 7 laws (point mass at 0 and off 0, standard Gaussian, shifted Gaussian with variance 2, Rademacher, Cauchy, a non-symmetric two-atom law). Compared with L* + remainder. All agree; the two initial mismatches (k=1, d=3, Cauchy and phi*) were coarse Gauss-Legendre artefacts and vanish (diff about 1e-11) with adaptive quadrature (attack2.py). S >= L* in every case; S(phi*) = L*.
- (b): best isotropic Gaussian scan stays strictly above L* (also at (2,5), (8,16): 0.06989 vs 0.05690, 0.01583 vs 0.01479, matching the quoted numbers).
- (c): complete monotonicity of y -> phi*(sqrt(2y)) to order 6 at 7 points for 7 (k,d) pairs (no violation); lim e^y phi*(sqrt(2y)) = 2^-(d-k)/2; E tau = 2.000 at (4,5), 3.000 at (5,9); divergent slope at 0 for k = 2, 3. No counterexample.

**Proof.** Read line by line. Step 1 (Beta slice, independence of R and utilde), steps 3 to 7 (Tonelli, completing the square, strict Cauchy-Schwarz from a non-degenerate R), step 8 (substitution r = 1/(1+w), checked numerically), step 9 (a.e. to everywhere by continuity), step 10 (two-sided x^-b bounds on N force c = 1/2, then N(2x)=N(x) contradicts decay) are correct. Steps 11, 13 to 15 are correct given step 12. Step 12 cites a real, standard fact: x^(beta-1)(1+cx)^(-gamma) is HCM, HCM is in GGC, GGC is in the self-decomposable class (Bondesson 1992). Hypotheses are met (beta prime with b, a' > 0, needs k >= 2). First error: none.

**Coq.** Compiles with standard axioms only. For a finite list of positive weights c_i and values G_i, at one frequency, it proves: sum c_i G_i |psi - G_i|^2 = A|psi - B/A|^2 + (C - B^2/A), the floor and its equality case psi = B/A, strict positivity when two G_i differ, B^2 <= AC, and the arithmetic (a'+b-1)/(a'-1) = (d-3)/(k-3). This is the algebraic core of (a)/(b) only; no measure theory, Beta law, characteristic functions, Gaussian exclusion or part (c). R1.md states this honestly.

**Verdict: PASS.** No counterexample; proof correct, with one cited classical theorem for (c) that I checked is real and correctly applied; Coq is faithful to its declared (narrow) scope.
