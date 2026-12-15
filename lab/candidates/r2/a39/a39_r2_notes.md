# a39 round 2 notes

Key fact from the harness: the probe StandardScales each dim on the 100 labelled points, so per-dimension scale tricks (anisotropic SIGReg targets) cannot matter; only subspace and geometry do. Two anomalies carried round 1: training on inputs encode() never sees (fix: clean target), and SIGReg forcing Gaussian marginals, which outlaws class clusters (fix: moment-only regulariser).

- c1: stack the three ~0.86 effects (clean target + mask-aware predictor, moment-only reg, superposition). Highest expected score, least novel.
- c2: coarse-graining views (RG from physics): predict the clean latent from blurred/block-averaged views, so only low-frequency shape survives in the latent, as in PCA's top components.
- c3: kNN-neighbour clean targets + whitening = Laplacian eigenmaps. Round-1 neighbour runs (0.79-0.82) all used SIGReg; my bet is that SIGReg was what blocked them.

Thrown away: test-time averaging over shifts/masks (round 1 versions scored 0.54-0.66); near-linear skip encoders (0.54, 0.80); exact Cholesky whitening (0.28); EMA target encoder (standard, no anomaly behind it); contrastive targets (risks rule 1); noise injection on the latent (no clear mechanism).
