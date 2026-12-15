# b662 r1 notes

Rebuilt from scratch: the probe sees clean images and has 10 labels per class, so the embedding must (a) be good on clean inputs and (b) put same-digit images close. The baseline wastes budget (1500-step cap, per-sample Python mask loop), so all three use vectorised per-sample views and a time-based cosine schedule.

- c1: asymmetric prediction. Masked student predicts EMA-teacher embedding of the clean image. Assumption dropped: both sides must be corrupted.
- c2: neighbour prediction. Each image also predicts its in-batch nearest neighbour's latent (graph diffusion borrowed from spectral methods). Assumption dropped: views come from one image. Risk: early wrong neighbours, hence the ramp.
- c3: information-theoretic reformulation. Gaussian mutual information, log residual variance minus logdet covariance, replaces MSE + SIGReg. Risk: numerically touchier; clipped and eps-guarded.

Thrown away: transformation-conditioned predictor (keeps nuisance information, hurts few-shot); patch-level I-JEPA with positional predictor (too much machinery for 8x8 in 15 minutes); hyperspherical embeddings (probe details unknown); only tuning lambda or width (not a new idea); differentiable batch whitening as output layer (too close to rule 2).

Nothing was scored; only the smoke test was run.
