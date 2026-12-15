# a52 r2 notes

Key fact from the harness: the probe applies StandardScaler, so per-axis scale (my r1 anisotropic SIGReg) is mostly undone. What matters is which directions the 16 dims span.

Law (c1): JEPA prediction loss under a whitening constraint is CCA between view and target. Per dim it costs residual_i/var_i, so it prefers predictable but tiny-variance pixel directions. Linear solve on the pool confirms: CCA-16 keeps only 30% of PCA-16's variance and overlaps it by 0.24. Under a soft constraint the same cost instead collapses dims: the archive models have spectra of about rank 8. Fix: a hard moment constraint plus a gain penalty gamma*||J||_F^2, which prices direction i at gamma/var_i. In the linear solve, gamma=0.01 (0.15*lambda_16) recovers 90% of PCA-16 variance. Check: the spectrum is now full rank.

c2: stack the three best r1 fixes (clean target, superposition, moment regulariser).
c3: conv encoder with a locality prior.

Thrown away:
- Isotropic pixel-noise views (Bishop's noise-as-Tikhonov). Linear check: they barely move CCA toward PCA (overlap 0.21 to 0.23).
- Gamma at or above 0.04, which just reproduces PCA.
- kNN-graph views, which scored low in r1.
- Test-time shift averaging.
- EMA target.
