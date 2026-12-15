# b799 r1 notes

Diagnosis: the baseline trains only on masked, shifted views but is probed on clean images, demands full invariance (discarding information PCA keeps), and wastes time in a per-sample Python masking loop.

- c1: masked/shifted context views predict the embedding of the clean, unshifted image (the encode-time input). Variable mask ratio (3 to 8 patches), vectorised views, cosine LR, no step cap.
- c2: predictor is told the relative shift and the target's patch mask, so the encoder can stay equivariant and information-rich instead of invariant.
- c3: small conv encoder plus 4-view centroid prediction (LeJEPA style), lower-variance targets and a better inductive bias for 1,300 images.

All three share vectorised per-sample shifts and masks, and stop at 0.8 of the budget (smoke test shows about 2 to 3 s fixed start-up overhead, same as baseline).

Considered and dropped: EMA target encoder (SIGReg already prevents collapse; extra cost); patch-token I-JEPA with a transformer (too slow on one CPU thread in 30 s); test-time averaging over shifts (not a training idea); VICReg replacing SIGReg (a setting change, not a new idea); raising EMB capacity via a projector head (probe must use 16-d, risk of mismatch).

Nothing was measured for accuracy; only the smoke test was run.
