# a78 r1 notes

Observations on the baseline: (1) it trains only on corrupted pairs (4 of 16 patches dropped) but encode() sees clean images with mask=ones, so the probed input is off the training distribution; (2) a hard 1500-step cap and a per-sample Python mask loop waste budget; (3) the shift is shared by the whole batch.

All three candidates share a fix: vectorised per-sample shift/mask, and a time guard instead of the step cap. They then differ in what the loss selects for:
- c1: the target is the clean image's latent (I-JEPA asymmetry); the predictor sees the hidden-patch map. This changes the assumption that both views must be corrupted.
- c2: the population as augmentation. Half the targets are views of a kNN neighbour in the encoder's own embedding space, giving real writer variation instead of hand-designed nuisances.
- c3: superposition. Predict the latent of a pixel mixture from the components' latents, which biases toward near-linear, variance-preserving structure the 10-shot probe likes.

Thrown out: tuning the SIGReg lambda or mask ratio (just pushes harder), pixel-space kNN pairs (too close to fitted features under rule 2), curriculum masking, test-time view averaging (helps noise, not selection), and EMA target encoder (LeJEPA does not need it).

Smoke test: the 3s smoke runs show about 5s, but baseline.py shows the same. That is a one-time torch lazy-import cost (about 3s) on a loaded machine. A 30s run returns in about 24s.
