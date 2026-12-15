# a80 round 2 notes

Checklist reading of round 1: the only reliable gains came from not wasting the budget (wall-clock training, warmup+cosine, vectorised per-image views, pre-importing torch._dynamo), EMA weights (best, 0.824) and shift-averaged encoding (0.819). Multi-view mean targets, VICReg add-ons and EMA *target* encoders all hurt.

- c1: stack all proven fixes (budget, EMA weights, 9-shift + centre encode). Lowest-risk; tests whether the gains add.
- c2: standard projector head. Prediction and SIGReg in a 64-d projector space so the invariance is absorbed there and the 16-d rep keeps more information (rep also SIGReg'd so it stays spread). Same training fixes, plain encode.
- c3: standard MNIST affine augmentation (rotation, scale, shear, sub-pixel translation) in each view before masking, so the latent ignores deformations that PCA cannot. Same fixes, plain encode.

Discarded: more SIGReg directions or extra anti-collapse terms (scored low in r1), multi-view mean targets (0.70-0.72), EMA target encoder (0.78-0.81), checkpoint selection by held-out JEPA loss (0.77), wider encoder (more params, fewer steps in 30 s), larger lambda sweeps (one setting per idea, no tuning signal allowed).
