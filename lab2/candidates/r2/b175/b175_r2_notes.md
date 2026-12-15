# b175 round 2 notes

All three build on the round-1 winner pattern (0.843-0.859): masked, shifted context views predict the embedding of the clean, unmasked image, which is exactly what encode() sees. Each adds one different idea.

- c1 (data-use): add latent prediction of a mutual nearest neighbour's clean embedding (pixel kNN, then re-mined in latent space). Neighbour prediction alone (b456 c3, 0.829) beat the baseline; mutual kNN should be purer, and combining with clean targets should stack.
- c2 (views): replace 1-pixel shifts with small affine warps (rotation, scale, shear, sub-pixel shift). These match real within-class handwriting variation, so the invariance is class-preserving.
- c3 (objective): add an in-batch identification term (softmax over negative squared latent distances) so the encoder keeps instance information like PCA does, instead of only being invariant.

Timing: under machine load, setup took up to 1.6 s, so the clock now starts at train() entry and training stops at 75% of the budget.

Thrown away: a conv encoder (scored low in round 1), an expansion projector (0.670), conditioning the predictor on the transform (0.653), and an EMA target on top of clean targets (too similar to my round-1 c3).
