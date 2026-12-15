# notes (m51, Area B)

Starting point: the kernel form of population SIGReg (known) gives S = sqrt(2pi) E exp(-D^2/2) - 2 sqrt(pi) E exp(-Y^2/4) + const, so near collapse S = s0 - kappa Var + ..., kappa = sqrt(2pi)(1 - 2^(-3/2)). A local threshold alone looked too close to linearised-stability prior art, so I asked whether the tangent bound S >= s0 - kappa Var holds globally and for every centred law. It does (supporting-line inequality for g(x) = h(x^2/2) plus h(2x) >= 2h(x)), which gives R1: local and global thresholds coincide, no Gaussian assumption.

R2 is the per-direction version; it needs Gaussian data so that the projected law depends on W only through its variance.

Ideas considered and dropped:
1. Boundedness and collapse value of SIGReg_pop as a standalone result: immediate from the known kernel form, likely known; kept as a remark in R1.
2. Local Hessian threshold only: subsumed by R1, and nearest to prior art.
3. Non-centred data or an encoder bias: my Jensen route fails pointwise when the mean is non-zero; could not prove in time.
4. Per-direction theorem for non-Gaussian data: projection changes the law's shape, could not prove.
5. Optimal variance in d = 1 Gaussian case (always below 1): only an implicit equation, weaker than R1/R2.
6. Thresholds for the truncated 17-point or finite-sample statistic: no time; R1 and R2 are population-only.

Both check scripts evaluate S from its definition, not from the formulas used in the proofs.
