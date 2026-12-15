# Referee report: m03/R1 (refO)

**Numeric attack (attack.py, 385 checks, written from the statement only; output in attack_output.txt).** (A): exact identity on random realisable K (||K||<=1), orthogonal K, antisymmetric K (S=0), K=0, K with both +rho and -rho attained, n up to 20, d in {1, n/2, n}; plus a 400k-sample Monte Carlo with non-Gaussian joint law; uniqueness of P. (B): global minimum over the sphere by multi-start BFGS vs 1-rho(S)^2, minimiser is an eigenvector at |lambda|=rho, converse for every such eigenvector. (C): n=2..15, 40, 101: value, h and h~ eigenvectors, simplicity (exactly 4 minimisers), w_n^2, constrained minimum sin^2(pi/n) by direct optimisation, product identity at 50 digits, fair-coin Monte Carlo, C4. No counterexample.

**One statement defect (confirmed, minor):** the n=2 sentence of (C3) says "the optimum is w = +-(1,1)/sqrt2". Sympy finds four minimisers; +-(1,-1)/sqrt2 with p=-1/2 also has loss 3/4. This contradicts nothing in (C1), which lists all four, but the sentence is incomplete.

**Scope of "Consequence".** It is stated for shared-encoder linear JEPA without restricting d, but the proof (step 13) only covers d=1. attack_d2.py shows numerically that erasing e_n is also strictly worse for all 2<=d<n, n<=7, so it looks true, but it is unproven for d>=2 (and vacuous at d=n, where W cannot erase e_n).

**Proof.** Read line by line; every step holds. Step 1 uses E[xx'^T]=K^T correctly; step 4 handles the case where both +-rho are eigenvalues and the S=0 case; step 6 is the standard path-graph spectrum with a correct simplicity argument; step 8 normalisation and step 11 (n-1 block, n=2 case, both angles in (0,pi)) are right. The only citation (numerical radius of the Jordan block) is classical and is reproved in steps 6-7 anyway.

**Coq.** Recompiled: PASS, standard axioms only. MAIN theorems prove, for every n>=1 and every real w: |w^T J w| <= cos(pi/(n+1))|w|^2; for unit w and any p, 1-2p w^T J w+p^2 >= sin^2(pi/(n+1)) with equality attained; with w_n=0 (n>=2) the same expression is >= sin^2(pi/n); and sin^2(pi/(n+1)) < sin^2(pi/n). This is the deterministic core of C1 (value) and C3 (lower bound and strict gap). Not covered: the expectation-to-loss reduction, (A), (B), the exact minimiser set, C2, attainment of sin^2(pi/n), the product formula, C4. The file says so honestly.

**Verdict: PASS_NARROWED.** (A), (B), (C1)-(C4) hold as stated except that the n=2 optimum set has four elements; the Consequence is certified for d=1 only.
