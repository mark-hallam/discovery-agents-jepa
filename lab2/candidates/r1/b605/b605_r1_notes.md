# b605 r1 notes

Diagnosis of baseline: (a) hard cap of 1500 steps and a Python per-sample mask loop, so it is under-trained; (b) one shift shared by the whole batch; (c) the encoder never sees an unmasked image in training but only unmasked images at test; (d) invariance-only objective gives no pressure towards class structure, which is what a 10-shot probe needs.

- c1: four vectorised per-sample views, each predicts the mean embedding of the other three; warmup+cosine LR over the whole time budget. Addresses (a), (b).
- c2: MLP JEPA plus a stop-grad nearest-neighbour latent target (top-3 neighbours from clean embeddings of the unlabeled set, refreshed periodically, after 30% warm-up). Addresses (d). Risk: early wrong neighbours merge classes.
- c3: small CNN encoder; masked context predicts the clean target view embedding; SIGReg on clean embeddings. Addresses (c) and adds a translation prior.

All share the vectorised views and time-based schedule (the loop stops at ~0.8 of the budget).

Thrown away: transformation-conditioned predictor (equivariance keeps nuisance info, likely bad for few labels); EMA target encoder (SIGReg already prevents collapse); VICReg covariance instead of SIGReg (too close to whitening, less novel); test-time averaging over shifted views (not a training change).

Nothing here was measured for accuracy; only the smoke test was run. The smoke runs overran their 3 s budget (3.5 to 6.3 s) on a heavily loaded machine.
