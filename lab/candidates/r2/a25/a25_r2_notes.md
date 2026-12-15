# a25 round 2 notes

Round 1 said the single biggest lever is predicting the latent of the CLEAN image (the probe-time input) from a masked/shifted context (0.85-0.86). All three candidates keep that core, plus cosine LR over the full budget, and each adds one different idea:

- c1 (variance reduction): two contexts per target, Polyak EMA encoder, and a fixed test-time average over the 9 one-pixel shifts. This is the safe bet: 10-shot probes reward low-noise features.
- c2 (richer views): random affine warps (rotation, scale, shear) as context. Slant and size are what separate digits from the same class, PCA can't be invariant to them, and shifts/masks don't teach that.
- c3 (cross-sample targets): the context also predicts the clean latent of a pixel-space nearest neighbour (used only for pairing). That pulls same-class manifolds together, like NNCLR.

Ideas I dropped: the expander (my r1 c3 scored 0.76), conv encoders (0.78-0.82), conditioning the predictor on the target mask (0.68), predicting the multi-view centroid (about 0.77-0.81), and standardising the outputs (unclear how the probe scales them, so not worth the risk).
