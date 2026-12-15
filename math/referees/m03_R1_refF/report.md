# Referee refF on m03/R1 (shared-encoder whitened linear JEPA, delay line)

**What I tested.** attack.py (written from SETTING and STATEMENT only) ran 2661 checks. (A): the identity against the raw joint second-moment matrix for n up to 40 and all d, with generic, orthogonal (||K||=1), skew, symmetric, +-rho and repeated-eigenvalue K, plus Monte Carlo with a skewed source. (B): global search over the sphere. (C1)-(C3): mpmath at 60 digits for n=2..40, 64, 100, with gap positivity up to n=10^12. Exact sympy spectra (n<=7) and exact enumeration over three source laws (n<=5) were also checked. 

**Results.** No counterexample. Two (B) failures at n=9 with orthogonal K were my optimiser stopping at a local minimum: the other-sign extreme eigenvalue (-0.99999 vs rho=1). followup.py confirms this, since 4 million random directions never went below 1-rho^2.

**Proof.** I checked steps 1 to 12 line by line and they are correct. This includes the transposes in step 1, the equality cases in step 4, simplicity in steps 6 and 7, and the n=2 boundary and angle bounds in step 11. No outside theorem is used except the spectral theorem.

**First error.** Step 13 / "Consequence". The sentence is stated for shared-encoder linear JEPA with no limit on d, but C2 and C3 are proved only for d=1. For 2<=d<n nothing is proved; "Not claimed" admits this. My numerics suggest it holds: there is a strict gap for every 2<=d<n with n<=7, and for d=n-1 with n<=40, and n=3, d=2 gives exactly 7/8 against 1. Minor: the n=2 sentence lists only +-(1,1)/sqrt2 as "the optimum" and leaves out the +-(1,-1)/sqrt2 pair (p=-1/2, loss 3/4) that C1 itself counts.

**Coq.** The file recompiled (PASS, only standard axioms). It proves, for all n>=1 and real w, that |sum w_i w_{i+1}| <= cos(pi/(n+1)) sum w_i^2. It then proves that 1 - 2p w^TJw + p^2 >= sin^2(pi/(n+1)) on the unit sphere, attained by the positive half-sine vector. With w_n=0 the bound is sin^2(pi/n), and sin^2(pi/(n+1)) < sin^2(pi/n). That is the deterministic core of C1 (value) and C3 (lower bound and strict gap), and it matches the file's own description. It does not cover: the step from expectation to loss, (A), (B), the "exactly four" minimisers, C2, attainment in C3, the gap product formula, or C4.

**Verdict.** PASS_NARROWED. (A), (B) and (C1) to (C4) are true and correctly proved. The Consequence is certified only for d=1.
