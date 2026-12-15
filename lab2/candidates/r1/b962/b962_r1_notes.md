# b962 r1 notes

Law: the loss rewards predictability across views, L = sum_i (1 - rho_i) under an isotropic constraint. With 1,300 images and a 256-wide MLP, rho_i -> 1 can be reached by instance hashing, which explains both low probe accuracy and "used but useless" dimensions. The probe standardises each dimension, so all 16 count equally: only what is predictable matters, not its scale.

Kept:
- c1: masked context predicts the clean image's embedding; removes the train/probe input mismatch (baseline never sees unmasked input).
- c2: target is a latent nearest neighbour's view (assumption dropped: target must be the same image). Hashing is no longer predictable; neighbourhood features are.
- c3: Rao-Blackwell (Monte Carlo): leave-one-out mean of 3 other views cuts target noise from s^2 to s^2/3; Polyak-averaged encoder.

All three: per-sample shifts, vectorised masks, time-based cosine schedule to 82% of budget (baseline stops at 1,500 steps).

Thrown away:
- Noise-whitened output gains 1/sqrt(1-rho_i) with a diagonal predictor: derived cleanly, but the probe's StandardScaler cancels any per-dimension gain.
- Post-hoc CCA rotation: breaks rule 2.
- Conv encoder, nested dropout, dropping SIGReg for a cluster prior: not fundamental or too risky untested.

Not measured: no accuracy was run, per the rules. Smoke start-up overhead is about 2s (baseline shows the same).
