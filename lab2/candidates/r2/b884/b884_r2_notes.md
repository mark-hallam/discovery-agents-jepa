# b884 round 2 notes

The probe standardises features (StandardScaler, then LogisticRegression), so the scale of each dimension does not matter. Only what the 16 features contain does. In round 1, the two directions that worked were clean-image targets (0.833) and cross-image neighbour targets (0.828). I kept the clean target as the base for all three candidates and changed something different on top each time.

- c1: Simard-style affine distortions as context views. This brings in OCR domain knowledge: same-class digits differ mostly by small rotation, scale and shear, and 1-pixel shifts do not cover that.
- c2: Reynolds group averaging moved into the encoder, which makes it exactly shift-invariant, combined with shift-tolerant neighbour targets.
- c3: diffusion-maps targets. Clean latents of the whole dataset are diffused two hops on a pixel kNN graph and mixed into the target.

Ideas I threw away:
- An anisotropic SIGReg prior that would put predictable features on high-variance axes. Scaler makes it moot.
- Coarse-grained (renormalisation-style) context views. 4x4 digits lose the detail that separates 3/5/8.
- Temporal-ensembling memory-bank targets. Too close to b354_c2 (0.810).
- Annealing SIGReg late in training. Just a tweak.
- Test-time augmentation alone (c2 covers it).
