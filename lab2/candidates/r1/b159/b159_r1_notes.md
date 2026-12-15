# b159 r1 notes

Baseline weaknesses: (a) train/test mismatch: the encoder trains on masked, shifted inputs but encode() feeds clean centred ones; (b) only two views with one fixed, easy mask; (c) nothing links different images of the same digit, which a 10-labels-per-class probe needs; (d) a per-sample Python mask loop and a 1500-step cap waste the budget.

All three share a vectorised view function, time-fraction cosine LR and a time-guarded loop.

- c1: predict the clean-image embedding from masked views; SIGReg on clean embeddings. Targets (a).
- c2: 6 views, 3 to 9 dropped patches, predict the view centroid. Targets (b).
- c3: after warm-up, also predict a latent-space nearest neighbour's embedding. Targets (c).

Dropped: conv or patch-token encoder (slower on one thread, uncertain gain on 8x8); EMA target encoder (SIGReg already prevents collapse); wide embedding plus fitted projection (breaks rule 2); VICReg swap (a setting, not an idea).

Nothing was scored; only smoke tests ran. The loop stops when elapsed plus twice the slowest step reaches 0.8 x budget. Smoke runs overshot 3 s (3.3 to 4.3 s) on a loaded machine (load about 10 on 4 cores); full-budget timing is unverified.
