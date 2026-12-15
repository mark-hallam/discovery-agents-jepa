# b159 round 2 notes

Round 1 showed one clear lever: masked context views predicting the embedding of a CLEAN view (0.83-0.84), which removes the train/probe input mismatch. Latent-neighbour targets and conv encoders did not help. All three new candidates keep masked-to-clean as the base and add one different idea each:

- c1 (objective): I-JEPA-style part prediction. A position-conditioned predictor also maps the context code to the encoder's latent of one target quadrant shown alone. Invariance-only training lets the 16-d code drop local stroke layout that PCA keeps; this asks the code to retain it.
- c2 (views): affine warps and stroke-intensity jitter on context views. Shift+mask never models writer variation, which is what a 10-shot probe must ignore.
- c3 (target encoder / inference): EMA teacher as target, and encode() uses the EMA weights averaged over 5 small shifts, to reduce noise in the probe features.

Discarded: wider-latent projector (r1 scored 0.59), neighbour targets (no gain over 3 tries), a conv encoder (lower twice), and k-NN feature tricks (rule 2).

Smoke tests ran at 3.1-4.0 s against the 3 s budget while machine load was about 10. The baseline itself took 6 s under the same load, so the overrun is contention plus fixed startup cost. Each loop stops at 0.78-0.8 of the budget.
