# b689 r1 notes

Assumption everyone takes for granted: the two views are symmetric corruptions of the same image, and the 16-d isotropic-Gaussian loss space is also the output space. I asked what breaks if each part is false.

- c1 (views): "both views must be corrupted" is false at test time, where only clean, unshifted images are encoded. Masked views now predict the clean image's latent, so the test distribution is trained on.
- c2 (architecture): "loss space = output space". SIGReg forces equal variance on nuisance directions. Moved prediction and SIGReg to a 64-d projector; output is a batch-normalised 16-d bottleneck.
- c3 (data-use): "the target is the same image". Half the targets become a latent nearest neighbour after warm-up, pushing class-level invariance for the 10-shot probe.

All three share a vectorised view maker (per-sample shifts, no Python loop) and a time-based cosine schedule, so more steps fit.

Thrown away: EMA target encoder (LeJEPA says unnecessary; more knobs); standardising outputs with X statistics (too close to fitted whitening); shift-conditioned predictor (keeps nuisance info in 16 dims); test-time shift averaging (small, not a new idea); conv encoder (step cost on one thread).
