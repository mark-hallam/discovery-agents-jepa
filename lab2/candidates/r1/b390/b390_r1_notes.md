# b390 r1 notes

Diagnosis: the baseline trains the encoder to be invariant to masking, which throws information away, while PCA keeps it; and its predictor/pairing say nothing about classes or linearity, which is what a 10-shot linear probe rewards.

Shared plumbing in all three: vectorised per-sample shifts and masks, no 1500-step cap, time-based cosine LR (more updates in 30 s).

- c1: assumption "views should map to the same latent" dropped. Complementary patch sets, predictor conditioned on the target mask, plus masked->clean prediction; SIGReg also on clean views (test distribution).
- c2: assumption "positives come from the same image" dropped. Mutual latent kNN targets after warm-up (manifold learning).
- c3: closed-form cross-fitted ridge predictor (system identification), so the loss rewards linear predictability.

Thrown away: EMA target encoder (SIGReg already prevents collapse, adds lag); conv encoder (8x8 too small, slower per step); test-time shift averaging (inference trick, not a training idea); wider embedding then projecting (rule 5); pixel-space kNN positives (leans on raw pixels, not latents); mixup views (blurs classes); hyperbolic latents (probe is Euclidean); tuning lambda only (not fundamental).

Nothing was scored; only smoke tests were run.
