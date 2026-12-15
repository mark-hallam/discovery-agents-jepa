# b296 r1 notes

Assumption taken for granted: the probed 16-d embedding is trained only on corrupted views, must itself be the view-invariant, isotropic-Gaussian prediction space, and that is what a 10-shot linear probe on clean images wants. If false, the baseline wastes capacity on a train/test input mismatch and erases cluster structure.

- c1: masked, shifted contexts predict the embedding of the clean image, the exact test-time input. No stop-grad; SIGReg prevents collapse.
- c2: complementary patch halves (no shared pixels) predict each other and the full image, with a predictor conditioned on the target mask. Blocks low-level copying.
- c3: prediction and SIGReg move to a 64-d expander latent; the probed code is a batch-normalised 16-d bottleneck, free of the Gaussian constraint.

All three: vectorised per-sample shifts and masks, time-based cosine LR instead of the 1500-step cap.

Discarded: EMA target encoder (SIGReg already handles collapse, slow to warm up in 30 s); conv encoder (fewer steps per second on one thread); shift-equivariant predictor (shift invariance probably helps digit classes); lambda sweeps (a setting, not an idea).

Untested: no accuracy measured, per the rules. Smoke shows about 3 s first-call overhead (baseline too), so train loops stop at 0.80-0.82 of budget.
