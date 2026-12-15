# b472 round 2 notes

Assumption everyone takes for granted: the views are "masked + integer-shifted copies" and the probed network is "the deep online MLP". Round 1 showed that the one change that clearly works is a CLEAN target (0.84). All three candidates keep that objective (from b248_r1_c1) and change one other thing.

- c1 (architecture): PCA, a linear map, wins at 0.867, so the encoder becomes a learned linear projection plus a near-zero-initialised MLP residual. Nonlinearity is used only where it pays.
- c2 (views): contexts are affine-warped (rotation, scale, shear, sub-pixel shift) and thickened digits, which mimic within-class variation. The invariance the 10-shot probe needs then comes from prediction.
- c3 (target encoder): an EMA teacher supplies clean targets and is the encoder the probe reads, as a temporal ensemble that should be smoother on 1,300 images.

All three start the clock at train() entry and use 80% of the budget, because about 3 s of one-off torch start-up was falling outside the timer.

Discarded: test-time averaging over shifts (my r1 c1 used it and scored 0.787), non-Gaussian regularisers and projector bottlenecks (all of them scored low in r1), complementary-half views (0.718), and nearest-neighbour targets (already explored by others, about 0.83).
