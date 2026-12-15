# b812 round 2 notes

Base: b638_r1_c3 (0.920). My own r1 moment-regularizer (0.835) used the same idea but kept the slow per-sample view loop and the 1500-step cap, so step count seems to matter as much as the regularizer. All three r2 files keep b638's vectorised views and time-based cosine LR, and add a guard that stops before a step would overrun.

- c1: combine the two r1 winners: moment-only regularizer plus a clean, unshifted target predicted by two variably masked contexts. A light context-to-context term keeps the symmetric signal.
- c2: architecture assumption. A small conv encoder (2-channel masked image + mask) gives shift robustness from structure instead of from 1,300 samples. Sized to about 1.6x the MLP's cost per step.
- c3: per-sample MSE assumption. Add a batch-relative InfoNCE on predicted vs target latents (weight 0.3) so predictions cannot drift toward the batch mean.

Discarded: variance-ordered (Matryoshka) dimensions, because the probe applies StandardScaler, which removes any variance ordering. Discarded: a larger CNN, too few steps in 30 s on one thread. Discarded: more nearest-neighbour targets, which were weak in r1 (0.79 to 0.82).

Note: under heavy machine load, smoke shows a fixed overhead of about 2-3 s on the first call. A warm second call finished in about 2.6 s for a 3 s budget.
