# b248 r1 notes

Assumption everyone takes for granted: the two views are symmetric, overlapping corruptions of one image, and the embedding should look Gaussian. I asked what happens if each part is false.

- c1: views need not both be corrupted. encode() only ever sees clean images with an all-ones mask, which the baseline never trains on. Target = clean-image embedding, context = heavily masked view (6/16 patches dropped); SIGReg mainly on clean embeddings.
- c2: views need not overlap. Complementary halves share no pixels, so prediction must rely on digit-level content.
- c3: embeddings need not be Gaussian. Ten digit clusters are multi-modal; second-moment-only variance/covariance regulariser allows clusters.

All three also vectorise masking/shifting, remove the 1500-step cap and use a time-driven cosine LR, so they are confounded with "more steps"; a fair attribution needs a baseline with the same loop.

Discarded: conv encoder (architecture change hides the question), EMA target encoder (SIGReg already prevents collapse), projector head before the loss (16-d bottleneck cannot fill a wider Gaussian), shift-equivariant predictor (probe wants invariance), multi-view centroid target (variant of c1).

Nothing here is measured; smoke test only.
