# Referee report: m51/R1 (refO)

**Tested (attack.py, attack_output.txt; written from SETTING/STATEMENT only).** I derived the kernel form of population S independently and checked it against direct mpmath quadrature. Then:
- I minimised (S - s0 + kappa·E Y^2)/E Y^2 over centred discrete laws with 2 to 10 atoms, scales 1e-3 to 1e2 (300 Nelder-Mead runs), plus two-point heavy-tail laws and the Gaussian family.
- I ran 200 random full instances (n up to 3, d = 1 or 2, discrete joint laws, uncentred x', exact sphere averaging) testing (a) L(W)-L(0) >= (a·mu_min - b·kappa/d)·tr(WΣWᵀ), a third of them exactly at the threshold a·mu_min = b·kappa/d.
- I tested (b) by checking the second difference quotient at t = 1e-3 against (a·mu_min - b·kappa/d)·qᵀΣq.

In double precision, 206 near-degenerate optimiser points showed negative ratios. All of them came from cancellation and turned positive when recomputed at 60 digits. No counterexample survived. Every matrix and limit test passed.

**Proof.** I checked it line by line and found no error:
- Step 1: Fubini is fine because the integrands are bounded and the measure is finite.
- Step 3(ii) and (iii): I verified the algebra by hand. (iii) uses exp(w) >= 1+w with w = cy - c²/2.
- Step 4: the identity is correct, E[Y'g'(Y)] = 0 holds by independence and integrability (|g'(y)| <= |y|), and strictness holds.
- Step 5: E_u uuᵀ = I/d is correct, the row-wise Rayleigh bound is correct, and the exceptional set of u has measure zero.
- Step 6: the dominated-convergence bound (1-e^{-τ²x})/τ² <= x is correct, the limit is -kappa·σ², and bounded convergence over u is valid. q exists because the Rayleigh quotient attains its minimum.
- Step 7: the lam* algebra is correct, including mu_min = 0.

No external theorem is needed.

**Minor issue (objection, confirmed).** The decimals in SETTING are wrong in the 5th to 6th digit. kappa = 1.620401349... (stated 1.620415) and s0 = 0.408923082... (stated 0.408864). The exact formulas are right and the proof uses only those, so this is cosmetic. Rerun: decimals.txt.

**Coq.** The Coq file compiles using only standard-library axioms. It proves:
1. For all real y, c: h((y-c)²/2) + c·y(1-e^{-y²/2}) - √2·h(y²/4) >= (2-√2)·h(y²/4). This is the pointwise integrand of step 4.
2. Strict positivity of the right side of (1) for y ≠ 0.
3. The algebraic identity relating the kernel form, s0, kappa and these terms, with the expectations treated as free reals.
4. The final arithmetic of step 5.

So Coq covers the deterministic core of part (a), and the R1.md FORMALISED section describes this accurately. It does not cover the Fourier/Fubini kernel formula, taking expectations, the sphere average, measure zero, or any of part (b).

**Verdict: PASS.** No counterexample, the proof is correct, and the Coq description is faithful.
