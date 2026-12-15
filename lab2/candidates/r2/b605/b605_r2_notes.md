# b605 round 2 notes

The round-1 lesson: the best runs (0.83-0.84) all predict a latent of the CLEAN image, the input encode() sees. All three new candidates build on b180_r1_c1's clean EMA-teacher target, each with a different main change:

- c1 (views): small random affine warps (rotation, scale, shear, sub-pixel shift) with light masking as context views. Handwriting varies roughly affinely, so the invariance learned is class-relevant, which PCA cannot.
- c2 (target/encode): the target is the teacher latent averaged over all 9 one-pixel shifts, and encode() pools the encoder over the same 9 shifts. This gives a lower-variance, shift-invariant target and a smoother probed feature.
- c3 (objective): a reverse, transform-conditioned predictor. The clean embedding plus a mask/shift code must predict the teacher latent of each corrupted view, which pushes the 16-d code to retain detail (PCA's strength), alongside the usual forward term.

Also fixed: t0 now starts at the top of train(), because optimiser setup can take about 2 s on first import.

Discarded: a stronger SIGReg weight alone (only a tuning change), a wider projector (b545_c2 and b180_c3 scored low), neighbour targets (did not work in round 1), and a conv encoder (0.729).
