# a18 round 2 notes

Key structural fact: the probe standardises each dimension, so spectrum/scale tricks (decaying SIGReg scales, anisotropic targets) cannot help; what matters is that all 16 dims carry class information and classes form tight clusters. The round-1 winners act on three independent parts: input mismatch (clean target), geometry (superposition/linearity), and the regulariser (moments only, no anti-cluster pressure).

- c1: stack all three in one method (batched encoder pass so the extra views stay cheap).
- c2: projector head. Probe a 16-d bottleneck, put JEPA prediction and SIGReg on a 64-d projector so Gaussianisation and invariance loss land on the head, not on the probed features.
- c3: Sinkhorn (optimal transport) prototype codes as an extra latent prediction target, which directly rewards many balanced, tight clusters.

Thrown away: Reynolds shift-averaging (failed in r1, 0.663), exact whitening (0.282), spectral reweighting (killed by StandardScaler), pixel-distance isometry/MDS term (too close to fitting PCA, rule 2 risk), EMA teacher (standard, small expected gain), elastic views (r1 c3 only 0.826), latent-neighbour views (0.82).
