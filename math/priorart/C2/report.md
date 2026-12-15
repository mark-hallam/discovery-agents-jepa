# Prior art, cluster C2 (LeJEPA collapse threshold, population SIGReg)

Five agents state one result at different generality. Seven sub-claims:

1. Kernel form of Epps-Pulley, collapse value S0 = 0.40892, Gaussian closed form: KNOWN
2. Local slope at collapse, c0 = sqrt(2pi)(1 - 2^(-3/2)) = 1.62040, c0/d when sliced: PARTLY_KNOWN
3. Global tangent bound S(Y) >= S0 - c Var(Y), sharp, any law, any window: NOT_FOUND
4. Linear LeJEPA: collapse is the unique global minimum iff lam <= d mu/(d mu + c0); local = global: PARTLY_KNOWN
5. Linear-predictor and maximal-correlation (any encoder) versions: NOT_FOUND
6. 1/d dilution of the SIGReg force: PARTLY_KNOWN
7. Gaussian optimum v* above threshold: PARTLY_KNOWN

Closest sources opened:
- Drive vs Decay (arXiv 2610.02344): local per-mode escape criterion; Table 3 lists a SIGReg escape condition. Local only. Appendix J was not readable; this is the main gap.
- Anisotropic Representations (arXiv 2609.37441): closed-form SIGReg in projected variance for Gaussian features, noncollapse for small noise. The slope c is one derivative of their formula; the collapse side is absent.
- Three Necessary Principles (arXiv 2608.08309): SIGReg positive at a Dirac; asserts without proof that collapse is never optimal. Our theorem contradicts that in the linear population model.
- Das and Chaudhari (arXiv 2611.31216), Limits of SIGReg: SIGReg weakens with dimension.

Depth: the core inequality is a five-line argument (1 - cos x <= x^2/2) and the threshold is a Rayleigh-quotient assembly. Not found in print, but exercise level. The one non-obvious point is that the sharp local slope is also a global bound, so the threshold is exact and distribution-free.

Not checked: full text of the ICML 2026 BHEP dynamics paper (OpenReview wall), classical statistics papers beyond snippets. NOT_FOUND is not a priority claim. m51's decimals for the constants are slightly off.
