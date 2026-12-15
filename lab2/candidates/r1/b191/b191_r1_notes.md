# b191 r1 notes

Assumption taken for granted: a "view pair" is two equally corrupted copies of the *same image*, and the embedding at test time behaves like the embeddings trained on. Both are questionable: the probe sees clean, unshifted images and has only 10 labels per class, so what matters is tight same-digit clusters on clean inputs, not per-image invariance.

- c1: positives can be other images. After warm-up, half the targets are views of a latent nearest neighbour (table refreshed every 40 steps). Risk: early wrong-class neighbours reinforce errors.
- c2: asymmetric views. Target = clean image embedding (matches encode()), three variably masked contexts predict it. Risk: less invariance pressure between corrupted views.
- c3: conv encoder on (image, mask) channels plus EMA weights for encode(). Risk: fewer steps per second on one thread.

All three share vectorised per-sample views, time-based cosine LR, no 1500-step cap (budget 0.85x).

Discarded: predictor conditioned on relative shift (keeps nuisance information in 16 dims, likely hurts the probe); predicting in a wider projector space (SIGReg dimension choice unclear); tuning lam alone (a setting, not an idea).

Nothing measured: smoke test only, no accuracy.
