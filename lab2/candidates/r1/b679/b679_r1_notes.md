# b679 r1 notes

Generated about ten ideas, kept three that change something structural.

Kept:
- c1: assumption "train inputs = test inputs" is false in the baseline (probe sees clean, unshifted, all-ones-mask images the encoder never saw). Masked contexts now predict the clean embedding; SIGReg on clean embeddings.
- c2: assumption "two views = same image" dropped. Tool from graph diffusion: target is a random mutual kNN neighbour in the encoder's own latent space, refreshed during training, after a self-only warm-up.
- c3: assumption "isotropic Gaussian is the right anti-collapse target" dropped. Coding-rate log-det term from lossy compression (MCR2) on sphere embeddings; cosine prediction.

All three: vectorised per-sample shift and masking, time-based cosine LR, no 1500-step cap, stop at 0.8 of budget.

Thrown away: heteroscedastic (Gaussian NLL) predictor (changes weighting, not what is learned); shift-conditioned predictor (equivariance likely hurts a 16-d invariant probe); frequency-domain masking (8x8 too small); top-half predicts bottom-half CPC style (loses whole-digit features); EMA target encoder (tuning, not fundamental); test-time shift averaging (inference trick); pixel-space kNN positives (too close to a fixed closed-form metric).

Untested for accuracy by rule; only smoke-tested. Timing checked at 3s and 6s budgets on random data.
