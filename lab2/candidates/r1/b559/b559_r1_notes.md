# b559 r1 notes

Assumptions questioned: (a) both views must be corrupted, (b) positives come from the same image, (c) the probed 16-d space must itself be isotropic Gaussian.

- c1: clean image is the prediction target and the only SIGReg input, so the probed embedding is the one being shaped; removes the masked-train / clean-test mismatch.
- c2: mean-shift (clustering) targets: EMA memory bank over all 1,300 images, target = half self, half mean of latent nearest neighbours. Aims at class compactness for a 10-shot probe.
- c3: loss and SIGReg in a 64-d expander; BN + light decorrelation on the 16-d bottleneck; encode averages 9 shifts.

All three: vectorised per-sample shifts, 0-6 dropped patches (clean input in-distribution), time-based warmup+cosine lr, no 1,500-step cap.

Discarded: patch-token I-JEPA with a transformer (too slow/complex for 30 s CPU); shift-conditioned predictor (equivariance probably hurts a linear few-shot probe); pixel-space kNN positives (close to a closed-form feature trick); heavier-tailed SIGReg target (weak rationale); bigger encoder only (a setting, not an idea).

Nothing was scored; only smoke tests were run.
