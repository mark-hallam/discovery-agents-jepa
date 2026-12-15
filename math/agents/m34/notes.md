# m34 notes (Area F)

Choice. The seed asked when the optimal encoder erases unpredictable directions and under which regulariser. Under hard whitening this is CCA (known), so I looked at the soft SIGReg penalty. Key observation: population SIGReg is finite at the point mass and its slope in the variance is exactly c0 = sqrt(2 pi)(1 - 2^(-3/2)). The question became whether the first-order (local) threshold is also global. It is, for every zero-mean law: S(P) >= S(delta_0) - c0 Var(P). The proof is two pointwise inequalities (a supporting line, i.e. Jensen, and H(2x) >= sqrt2 H(x)) applied to the kernel form of the Epps-Pulley distance. This gives an exact iff threshold lambda <= kappa/(kappa + c0) that does not depend on the shape of the future distribution, and a closed-form shrunk optimum in the Gaussian case.

Dropped ideas (all recorded in summary.json):
- hard-whitening collapse of unpredictable directions: known (CCA);
- VICReg soft-variance threshold: too elementary;
- d > 1 exact threshold: only a sufficient condition, iff not finished;
- zero weight on an unpredictable two-mode coordinate next to a predictable Gaussian one: not proved globally;
- single-point versus two-mode predictor loss gap: textbook conditional variance.

Caveats. d = 1 and linear encoder only. Population SIGReg, not the N-scaled truncated statistic. Novelty risk: an ICML 2026 paper on BHEP-regulariser dynamics and "Drive vs Decay" may contain the local threshold; I did not find the global inequality.
