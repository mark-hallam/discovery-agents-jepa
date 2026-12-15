# b377 round 2 notes

All three build on the best r1 recipe (b369_r1_c1, 0.843): masked shifted contexts predict an unmasked target, vectorised views, cosine LR. I also moved t0 to the top of train(), since setup (AdamW init) took 2-3 s under machine load before the clock started.

- c1, affine views: PCA cannot discard rotation, slant and scale, which are the main within-class variation in handwritten digits. Making contexts and target independently warped forces the clean latent to be invariant to them. Biggest expected gain.
- c2, shift-orbit centroid: the target is the stop-grad mean embedding over all 9 one-pixel shifts, and encode() returns the same orbit mean, so probe features match the training target exactly and are shift-invariant with less noise.
- c3, latent interpolation: a blended pair of images must predict the blend of their clean embeddings, pushing local linearity (PCA-like structure) on top of invariance. Most speculative.

Discarded: CNN encoders (all r1 CNNs scored low, too slow in 30 s); latent nearest-neighbour targets (r1 group scored at or below baseline); transform-conditioned predictor (0.626 in r1); wider prediction space (my own r1 c2, 0.588).
