# b369 r1 notes

Diagnosis: the baseline trains only on masked inputs but is probed on clean ones, caps training at 1500 steps regardless of budget, uses one shared shift per batch, and its targets are single noisy views. With 10 labels per class, what matters is tight class clusters in 16-d.

- c1: masked-to-clean. Heavily masked contexts (4 to 10 of 16 patches) predict the embedding of an unmasked target view. Matches the probe-time input distribution and forces part-to-whole inference.
- c2: nearest-neighbour targets. After warm-up, views also predict the latent of a view of a latent-space neighbour image (EMA encoder builds the table). Directly tightens clusters. Risk: wrong neighbours (4 vs 9) get merged.
- c3: small CNN encoder plus predicting the centroid of 4 views. Better inductive bias, lower-variance target.

All three share vectorised per-sample shifts and masks, time-based cosine LR, and no step cap.

Discarded: pixel-space or PCA tricks (rule-breaking); shift-conditioned predictor (encourages equivariance, the probe wants invariance); VICReg in place of SIGReg (drifts from LeJEPA, unclear gain); patch-token transformer I-JEPA (too slow on one CPU thread in 30s).

Nothing here was accuracy-tested; only smoke tests were run.
