# a55 round 2 notes

All three build on the best round-1 recipe (a72_r1_c1, 0.858): a shifted+masked context predicts the latent of the clean image, with gradients through the target and SIGReg on both. My own stop-grad version (0.847) did worse, so I kept gradients. Cosine LR added.

- c1: target and test feature are both the mean embedding over all 9 one-pixel shifts. The probe then sees a translation-smoothed feature, which is exactly what training targeted.
- c2: affine warps (rotation, scale, shear) on the context view. This injects a handwriting invariance prior that PCA cannot express. Different augmentation family from r1.
- c3: anisotropic SIGReg (power-law target spectrum). This makes the embedding PCA-like ordered, so a 10-shot L2 probe can discount weak dims.

Ideas I discarded:
- Near-linear encoders and conv encoders scored about 0.82 in r1, so no gain.
- Multi-view centroid targets scored low in r1.
- An EMA teacher was no better than the gradient-through clean target.
- Nearest-neighbour targets bend the JEPA rule.
- A wider expander scored 0.762.
- A mask-conditioned predictor scored 0.679.
