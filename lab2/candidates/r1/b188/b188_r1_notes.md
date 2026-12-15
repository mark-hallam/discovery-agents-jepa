# b188 r1 notes

Diagnosis of the baseline: (1) encode() sees a clean, unshifted image but training only ever sees masked, shifted views; (2) the loss asks for invariance to shift and mask, which discards position detail a linear probe on 16 dims could use; (3) the per-sample randperm loop and 1500-step cap waste the 30 s budget.

All three candidates share a vectorised view pipeline (per-sample shifts), no step cap, and a time-based warmup+cosine LR ending at 80% of the budget.

- c1: target is the clean image embedding, predicted from two masked/shifted contexts (5 patches dropped). Fixes the train/test mismatch.
- c2: predictor conditioned on relative shift and target mask, so the encoder can be equivariant rather than invariant.
- c3: 16-d embedding also predicts the 256-d hidden features of an EMA target encoder on the clean image (latent, not pixels).

Considered and dropped: VICReg covariance in place of SIGReg (SIGReg already does this; pure regulariser swap seemed low value); conv encoder (8x8 too small, slower per step); larger shifts (digits touch the border, risky); predicting from a fixed random-projection target (too close to rule 2); L2-normalised output (probe is scale tolerant).

Nothing was scored; only the smoke test was run.
