# Notes (m47, Area E)

Choice. The seed question "what does the isotropic-Gaussian target force when the latent is binary" has an exact answer only if the objective reduces to one variable. For a binary latent every scalar encoder is two numbers, population SIGReg is three Gaussian integrals, and with x = exp(-v/4) the symmetric problem is convex (a x^8 - b x - c ln x). That gives (6/7) ln 2, the finite-batch correction and the collapse threshold. The outside tool was the two-Gaussian unimodality bound cosh y <= exp(y^2/2), which reduces all encoders to centred ones, plus a far-field bound.

Assumption questioned: "SIGReg's optimum has unit variance". False for a binary latent (0.594).

Dropped ideas (also in summary.json):
- O(d) as exact symmetry group of population SIGReg: true, near folklore.
- SIGReg as sliced-kernel MMD (Kummer kernel): known in kernel-slicing work.
- EP as L2 distance of smoothed densities: classical.
- 4-point latent nonlinear counterexample: no closed form.
- Binary latent with d > 1: no closed form.
- Gaussian scale mixtures: SIGReg strictly decreasing in scale on (0,1], so optimal variance exceeds 1 (Jensen). Checked numerically on two mixtures, not written up or formalised for lack of time. Not submitted; worth a follow-up.
- Kurtosis-sign conjecture, uniform latent, Gram-Charlier perturbation: not exact or not proved.

Limits of R1: d = 1 only, untruncated integral, expected statistic only. Prior-art search was two queries; arXiv 2611.31216 seen by title only.
