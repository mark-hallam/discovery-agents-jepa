# b830 r1 notes

Assumptions I questioned: (a) both views must be corrupted, (b) the probed embedding must be the isotropic-Gaussian space, (c) the target must be the same image.

Kept:
- c1: predict the clean image's latent from heavily masked views; SIGReg on the clean latents. Fixes the train (masked) vs probe (clean) mismatch.
- c2: mean-shift targets (nonparametric mode seeking): target drifts toward the kNN mean in the batch; variance/covariance regulariser instead of SIGReg so the latent may be clustered, which suits a 10-label probe.
- c3: conv encoder with a 16-d bottleneck; JEPA + SIGReg live in a discarded 64-d projector.

All three: vectorised per-sample shifts/masks, cosine LR, no 1500-step cap.

Thrown away: EMA teacher alone (SIGReg already prevents collapse); predictor conditioned on shift (keeps nuisance info the probe does not want); Sinkhorn prototype assignment (drifts from latent prediction toward clustering features); frequency-band views (8x8 too small); bigger batch or lambda sweeps (settings, not ideas); anisotropic SIGReg target spectrum (interesting, but arbitrary spectrum choice without measurement).

Untested for accuracy by rule; only smoke-tested. First train() call in a process carries about 3 s of warm-up, so loops stop at 0.80-0.82 of budget.
