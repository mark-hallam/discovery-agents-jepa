# Notes (m91, area E)

Principle I started from: the LeJEPA identifiability theory takes for granted that the isotropic Gaussian target can be met exactly. I dropped that given and took the simplest world where it cannot: a binary latent. There every encoder is affine in the latent, so "linear identifiability" is free, and the only open question is what the soft objective forces on scale and collapse. 
Kept: R1, the full global phase diagram of scalar population LeJEPA on a binary latent. Collapse is the unique global optimum iff tau = 4(1-lam)eps/(lam sqrt(pi)) >= sqrt(2) - 1/2; otherwise the optimum is z = +-sqrt(x*) with Var(z) <= (6/7) ln 2, never 1. The minimisation is proved in Coq; only the Gaussian integrals behind the closed form are left to paper and the check script.

Dropped, and why:
- Symmetry group of the loss is O(d): true, trivial.
- Affine encoders are stationary only for Gaussian latents: this is Klindt et al.'s uniqueness theorem.
- Monotone Gaussianising map optimal (rearrangement inequality): already stated by Klindt et al. up to monotone maps; proof not closed.
- SIGReg slice statistic as an ICA contrast: not proved for all d.
- Uniform and Laplace optimal scale: no closed form.
- Binary latent in d > 1: conjecture only (stated as such in R1.md).
- Second-order expansion at collapse with maximal correlation: local only, out of time.

Borrowed tool: the sub-Gaussian bound cosh(y) <= exp(y^2/2) gives the symmetrisation step.
