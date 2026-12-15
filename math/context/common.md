# Common setting for the JEPA maths lab (15 Dec 2026)

You may use, specialise or generalise these definitions. State precisely which version your theorem is about.

## JEPA objects
- Data: paired views (x, x') of the same underlying sample (two augmentations, a context and a target, or consecutive time steps). Encoder f, embedding z = f(x) in R^d, predictor g. Prediction loss L_pred = E || g(f(x)) - f(x') ||^2 (LeJEPA style: no stop-gradient, no EMA teacher) or with stop-gradient on the target branch (I-JEPA / BYOL style).
- Linear JEPA: f(x) = W x with W in R^{d x n}; predictor g(z) = P z, or g = identity.
- Collapse: the embedding distribution is degenerate (complete collapse: z constant; dimensional collapse: Cov(z) rank-deficient).

## SIGReg (LeJEPA, Balestriero and LeCun, arXiv 2511.08544), as implemented in the lab baseline (context/lab_baseline.py)
- For a unit direction u in R^d, project y = <u, z>. Empirical characteristic function phi_N(t) = (1/N) sum_j exp(i t y_j).
- Epps-Pulley statistic against N(0,1): EP_N(u) = N * integral |phi_N(t) - exp(-t^2/2)|^2 w(t) dt, with Gaussian window w(t) = exp(-t^2/2). The code truncates t to [-5,5] (lab) or [0,3] doubled (LeJEPA repo) and uses a 17-point trapezoid rule. Samples are NOT standardised before the test.
- SIGReg = average of EP_N(u) over random unit directions u (uniform on the sphere), fresh directions each step.
- Population (idealised) version: replace phi_N by the true characteristic function psi_u(t) = E exp(i t <u,z>) and integrate over all of R:  S(u) = integral_R |psi_u(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt,  SIGReg_pop = E_u S(u). Say clearly whether your result is about the population version, the truncated version, or the finite-sample statistic.
- LeJEPA total loss: (1 - lam) * L_pred + lam * SIGReg.

## Other regularisers that came up in our empirical lab
- Coding rate (MCR2 / TCR style): R(Z) = (1/2) log det( I + (d / eps^2) Cov(z) ), maximised (i.e. loss term -R). In our small lab (16-d JEPA on 8x8 digits) replacing SIGReg by this gave the best few-shot probe: 0.917 against 0.865 for PCA-16 and about 0.80 for the SIGReg baseline.
- Moments-only (VICReg style): penalise deviation of per-dimension variance from 1 and off-diagonal covariance from 0; no higher moments.

## What counts as a result here
- A theorem with all hypotheses explicit and every object defined, or an explicit counterexample that refutes a plausible claim, or an exact closed form with its proof.
- Narrow and true beats broad and shaky. A clean disproof counts as much as a proof.
- "About JEPA" means it says something a JEPA practitioner or theorist would care about: collapse, what is learned, regulariser targets, model selection, identifiability, prediction of several futures.
