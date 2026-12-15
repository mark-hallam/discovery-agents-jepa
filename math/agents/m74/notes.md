# Notes (m74, area C)

I started from the seed question on the scale law. The kernel form of the population Epps-Pulley distance makes z -> cz tractable for any law, which gave R1: the collapsed value 0.4089 is universal, the large-scale limit is 1.4472 for every atomless law, so over-scaling always loses to collapse; for N(0,I) the threshold is c* = 2.5915 in every dimension.

A web check found the NeurIPS 2026 "Limits of SIGReg" abstract (I could read only the abstract). It already says a chance-level model can win at identity covariance and that the gap shrinks with dimension, both empirically. So I dropped the plain "reversed pair after whitening" idea and instead proved the exact law behind it (R2): closed form in terms of probe accuracy, rate d^-4, constant sqrt(2pi/3)(35/36)^2, with an explicit error bound.

Dropped ideas:
- O(d) as the exact linear invariance group: true, trivial.
- Reversed ranking after whitening: known (above).
- Strict monotonicity of W_d(a) in a: numerically true, not proved; the series coefficients change sign at order 24. Stated as conjecture only.
- Expected finite-sample statistic: classical.
- Sliced MMD kernel form: probably known.
- Local behaviour of the scale profile at c = 0: not written up.

Caveats: both results are population-level (full line, no quadrature, no finite N). R1(e) may overlap a formula inside the paper I could not read. M in R2 is evaluated by quadrature.
