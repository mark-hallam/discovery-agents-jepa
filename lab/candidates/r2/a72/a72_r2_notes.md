# a72 round 2 notes

Round 1 showed the biggest win is closing the train/test gap: masked/shifted context predicting the latent of the clean image (0.858). All three r2 candidates keep that target and change one other axis.

- c1 (optimisation): two contexts per clean target, warmup + cosine LR over the time budget, EMA/Polyak encoder used at encode time. The r1 run used a constant LR and the noisy last iterate.
- c2 (views/data-use): class-preserving affine warps (rotation, scale, shear, sub-pixel shift) and stroke-gain jitter on the context. This targets the handwriting-style nuisance that a 10-shot probe cannot average out.
- c3 (objective): an ordered latent. Per-dim prediction error is normalised by target variance and weighted by a decaying importance, and the output is scaled by that importance, mimicking the variance ordering PCA gives.

Discarded:
- An anisotropic SIGReg prior on z/s. In a 30 s test run (embedding stds only, no probe) the weak SIGReg let the leading dims collapse, even at lam 0.4.
- Raw weighted MSE. Leading dims collapsed the same way, which is why c3 normalises each dim's error.
- Mask-conditioned predictors, multi-view centroid targets and expander heads. All scored low in r1.
- Conv encoders. Slow per step and they scored low in r1.

Timing: AdamW construction costs about 1 s, so t0 now starts at train() entry. A 30 s budget run returns in 25.5 s.
