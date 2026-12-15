# b874 round 2 notes

Round 1 says two things help: a clean (test-distribution) target, and neighbour/mean-shift targets. Everything still sits below PCA-16, so I looked for changes that alter what the encoder can represent, not more knob turns.

- c1 (architecture): every candidate assumed a pixel MLP. Shift and patch masking are spatial nuisances, so I added a shared 3x3 conv front end with pooling and a global max. A deeper 3-layer CNN was 3x slower per step (about 100 steps in budget), so I discarded it for a single conv layer.
- c2 (views + targets): combines the two best round-1 signals and adds small affine jitter (rotation, scale, shear), from classic MNIST augmentation.
- c3 (objective): InfoNCE-ranked latent prediction (CPC idea) on top of MSE + SIGReg, and shift-averaged encoding.

Discarded: more nested-dropout variants (0.823, no gain); coding-rate regularisers (two r1 tries scored low); complementary-patch prediction (0.766); a larger expander; whitening embeddings at encode time (too close to a fitted projection); ridge-solved predictor variants.

Timing: the first train() call in a fresh process has about 2-3 s of torch warm-up. All three use 0.8 of the budget, so they stay inside 1.25x at 30 s.
