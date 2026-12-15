# m29 notes (Area B)

I started with the Gaussian linear model: population SIGReg of N(0,v) is s(v) with s'(0) = -sqrt(2 pi)(1 - 2^(-3/2)), giving a local stability condition at collapse. That alone looked like "Drive vs Decay" with a constant filled in, so I questioned two assumptions: that SIGReg excludes collapse for any lam > 0, and that Gaussian data is needed for exact statements.

Plotting S against variance, the tangent line at collapse lies below the whole curve. A short Fourier identity proves this for any law, any nonnegative window measure and any target in [0,1] (R1), covering the truncated and 17-node versions in the code. Local = global at collapse follows, with explicit lam*.

For R2 I followed the factor N and the finite batch: the expected minibatch statistic has an extra term rewarding concentration, and at N = 1 collapse is optimal for every lam.

Dropped: sup/boundedness of S (trivial, known); Gaussian-only convexity proof (superseded); a pointwise proof (false at y' = -y); a Jensen proof (centred only); linear-predictor threshold (ran out of time); the non-collapsed minimiser for d > 1 (could not prove); maximal-correlation nonparametric iff (needs extra assumptions); finite-batch Gaussian optimum variance (other area); finite-batch bound for the lab quadrature (only N >= 6 by a crude argument).

Prior-art check: two web searches plus summaries of Drive vs Decay and the ICML 2026 BHEP dynamics paper. Novelty is likely, not certain.
