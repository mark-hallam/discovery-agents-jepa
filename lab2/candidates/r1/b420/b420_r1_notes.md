# b420 r1 notes

Baseline weaknesses I saw: test-time input (clean, unshifted) is never seen in training; views are mild (one shift per batch, 4 patches); steps are capped at 1500 and the mask loop is slow; nothing pulls different images of a class together.

All three candidates share a vectorised view pipeline, per-sample shifts, no step cap, and a time-based warmup+cosine LR.

- c1: EMA target encoder on the clean image, heavily masked contexts predict it; encode() uses the EMA weights. Aligns training target with probe input.
- c2: cross-image prediction to mutual nearest neighbours in the learned embedding, after warm-up. Aims directly at class compactness for the 10-shot probe. Risk: early wrong neighbours.
- c3: small conv encoder plus per-sample affine views. Risk: fewer steps per second.

Thrown away: patch-token transformer I-JEPA (too slow for 30 s on one thread); VICReg/Barlow replacing SIGReg (less of a new idea); L2-normalised cosine loss (conflicts with SIGReg's Gaussian target); pixel-space kNN positives (close to the spirit of rule 2); multi-crop with many views (a setting, not an idea).

Nothing was scored; only the smoke test was run.
