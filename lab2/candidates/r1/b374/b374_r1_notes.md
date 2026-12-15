# b374 r1 notes

Rebuilt from first principles: the probe sees clean images and needs class clusters from 10 labels; the baseline trains only on corrupted views, uses one shift per batch, a Python masking loop and a 1,500-step cap.

Shared plumbing in all three: vectorised per-sample shift and mask, time-based warm-up + cosine LR, no step cap.

- c1: assumption questioned = "the target is another corrupted view". Target is the clean image's latent; 3 heavily masked views predict it; SIGReg on the clean latents (the probe's distribution).
- c2: "a view must come from the same image" dropped. Nearest neighbours in the current embedding act as views (bootstrapped after warm-up).
- c3: perturbation theory borrowed from physics. Linear encoder plus zero-init, heavily decayed nonlinear correction; linear predictor.

Thrown away: EMA teacher (SIGReg already stops collapse, costs steps); shift-conditioned predictor (keeps nuisance info in 16 dims); conv encoder (slow on one thread, 8x8 too small); wide latent then learned 16-d bottleneck (two objectives, unclear); test-time averaging over shifts (blurs); mean of mean-pooled patch embeddings (loses layout).

Nothing was scored; only the smoke test was run.
