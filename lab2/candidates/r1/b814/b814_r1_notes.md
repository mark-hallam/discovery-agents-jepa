# b814 r1 notes

Diagnosis of the baseline: it stops at 1500 steps (far short of 30 s), uses one shift per batch, and its symmetric masked-vs-masked objective mostly rewards mask invariance. All three candidates share fixes for the first two (vectorised per-sample views, time-driven warmup + cosine LR, no step cap), then differ:

- c1: EMA target encoder on unmasked views, heavily masked context (6/16). Forces inferring the whole digit from a part.
- c2: small conv encoder plus LeJEPA-style multi-view centre prediction (2 global, 2 local views).
- c3: cross-image prediction of a latent nearest neighbour's embedding, ramped in after 25% of the budget, to tighten class clusters for the 10-shot probe.

Considered and dropped: test-time augmentation averaging in encode() (cheap, but not a method idea); L2-normalised output (may hurt a linear probe's use of scale); pixel-space kNN positives (too close to a fixed data-fitted structure, rule 2); VICReg instead of SIGReg (a setting change, less interesting); larger lambda sweep (cannot measure accuracy, so no basis to tune).

Risks: c3's neighbours can be wrong-class early (hence warm-up); c2 runs fewer steps per second; c1's EMA lag with a short schedule. Nothing was scored; only smoke tests were run.
