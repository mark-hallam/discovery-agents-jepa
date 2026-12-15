# C5 prior-art report: scale law and scale/shape sandwich for population SIGReg (m05/R1, m74/R1)

## Verdicts

1. **Closed forms** (kernel form, G(v), collapse value 0.40892): KNOWN. KerJEPA Prop. 1 shows EP is a Gaussian-kernel MMD, and G(v) is the textbook MMD between N(0,v) and N(0,1). Limits of SIGReg (abstract) says the population value depends only on the eigenvalues. Both agents disclaim this part.
2. **Sandwich** g = rho (v-1)^2, bounds rho(lambda_max) M <= SIGReg/sqrt(2pi) <= rho(0) M, PR form: PARTLY_KNOWN. Das and Chaudhari (arXiv 2611.31216) Prop. B.1 has the local second-order version with trace fixed at d: E eps^2 = 2 omega^2/(d(d+2)). Their c_1 with w = e^{-t^2/2} equals sqrt(2pi) rho(1), which I checked. New here: an exact global two-sided bound with attained constants, plus the scale term. Neat algebra, exercise depth.
3. **Large-scale limit** (kappa_inf = 1.4472 for atomless laws; rescaled always loses to collapse eventually): PARTLY_KNOWN. The scale sensitivity is published (162x in Limits of SIGReg; VISReg says SIGReg mixes scale and shape). The limit itself was not found. It is a Wiener-type atom formula via bounded convergence, folklore depth.
4. **Gaussian threshold** c* = 2.59149 (v* = 6.71583): NOT_FOUND. Calculus plus root finding. I confirmed the constants numerically.
5. **Reversal** (sqrt2-rescaled perfect encoder loses to a rank-r collapsed encoder at chance for r >= 14): PARTLY_KNOWN. Limits of SIGReg shows chance-level beating perfect with a different (mixture) construction. Das and Chaudhari show SIGReg is weak against rank collapse. This pair is an immediate corollary of 1 and 2.

## Overall

This cluster is mostly an explicit, global sharpening of Das and Chaudhari's local expansion and of Limits of SIGReg's empirical findings. The items worth keeping are the sharp sandwich identity and the d-free threshold c*. Neither is deep.

## Limits

The Limits of SIGReg full text was blocked by OpenReview. That is the main residual risk for items 1, 4 and 5. The appendices of LeJEPA and KerJEPA were only partly read, and the classical originals were not opened. NOT_FOUND is not a priority claim.
