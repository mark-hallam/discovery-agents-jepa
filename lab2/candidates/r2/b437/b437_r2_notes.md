# b437 round 2 notes

Law: with SIGReg whitening, the JEPA loss is tr(Z^T L Z) for the Laplacian L of the pairing graph (which view predicts which), i.e. Laplacian eigenmaps. Same-image pairs give a nearly disconnected graph (one component per image), so the 16 kept directions are arbitrary: the explanation for both losing to PCA and wasting dimensions. Neighbour pairs (round 1's best, 0.855/0.843) connect each class, giving C-1 = 9 smooth class directions.

- c1: make the graph better from step 0: consensus of shift-tolerant pixel rank and learned latent rank, k = ln(N/10) ~ 5 (kNN connectivity bound).
- c2: different tool (optimal transport): predict Sinkhorn-balanced prototype codes (K = 30 = 10 classes x 3 styles) alongside MSE, rewarding clusters SIGReg cannot.
- c3: 16 > 9, so whitening gives 7 within-class directions equal scale. Anisotropic SIGReg target (sigma 1 x9, 0.5 x7) puts predictable features in large dims.

Discarded: test-time shift-orbit averaging (Reynolds failed in r1), post-hoc Wiener shrinkage (0.725 in r1), conv encoder (slow per step), multi-hop diffusion targets (lower purity), second-moment-only regulariser (scored low twice).
