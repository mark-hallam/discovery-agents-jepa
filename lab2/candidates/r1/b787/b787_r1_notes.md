# b787 r1 notes

Diagnosis: baseline caps at 1500 steps, shifts a whole batch together, and regularises masked embeddings although the probe sees clean images. A 10-shot probe rewards tight class clusters.

Shared plumbing in all three: vectorised masking, per-sample shifts, no step cap, time-based cosine LR, stop at 0.85 of budget.

- c1: 50%-masked view predicts the clean view's embedding; SIGReg mainly on clean embeddings (train/test match).
- c2: four views (2 light, 2 heavy masks); each predicts the centroid of the light views (lower-variance target).
- c3: also predicts a view of a latent nearest neighbour (top-3, refreshed every 25 steps, ramped in from 20% of time).

Discarded: EMA target encoder (SIGReg already prevents collapse); conv encoder (slow, 8x8 too small); shift-conditioned predictor (keeps shift information); larger SIGReg weight (untestable without a probe); output whitening (rule 2).

Not measured: any accuracy, and the 30 s run. Smoke runs took 3.3 to 6.2 s for a 3 s budget on a loaded machine; a random-data timing check showed a one-time first-call warm-up of about 1.4 s, with later calls returning at 0.85 of budget.
