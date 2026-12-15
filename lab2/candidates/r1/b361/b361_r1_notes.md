# b361 r1 notes

Assumption taken for granted: the two views show the same content, so "prediction" is really invariance inside the 16-d code. If that is false, the code throws away whatever the augmentations vary, while PCA keeps it. The probe also only sees clean, centred, unmasked digits, which the baseline never trains on.

- c1: the 16-d code of a masked view predicts the wide 256-d hidden latent of an EMA target encoder on the clean image. The bottleneck must keep what is predictable, not only what is invariant.
- c2: the target is always the clean centred image; four heavily masked local views predict it, with a masking curriculum. Fixes the train/test input mismatch.
- c3: disjoint views. Context predicts the latent of the complementary patches, with the predictor told the target mask and relative shift.

All three: per-sample shifts, vectorised masks, time-based cosine schedule (no 1500-step cap), stop at 0.82 of budget.

Thrown away: swapping SIGReg for VICReg, nearest-neighbour targets, conv encoder (too slow on one thread), larger embedding then slicing (breaks the spirit of rule 5).

No accuracy was measured.
