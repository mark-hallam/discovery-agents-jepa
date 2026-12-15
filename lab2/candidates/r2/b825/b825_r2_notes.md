# b825 round 2 notes

Assumption named: the representation is "one pass of a flat MLP on one clean, centred copy, taken at the final iterate". All three candidates keep the best round-1 objective (b361_r1_c3: disjoint complementary-patch prediction plus prediction of the clean full-image latent, SIGReg) and attack a different part of that assumption.

- c1 (architecture): a small convnet on (pixel, mask) channels. Shared local stroke filters and translation equivariance should use 1,300 images far better than an MLP that relearns each detector per position under shifts.
- c2 (target / views): the code is the mean embedding over all 9 one-pixel shifts of the clean image, both as the training target and at encode time, so probe features are shift-smoothed and exactly match the target.
- c3 (architecture + optimisation): a learned linear path plus gated MLP residual (PCA shows linear is already strong), with EMA weight averaging for the encoded model.

Discarded: shaping SIGReg toward a decaying PCA-like spectrum (the verifier standardises each dimension, so per-axis scale is undone); latent mixup targets (push toward a linear map without new information); more nearest-neighbour targets (scored 0.82 in round 1).

Smoke times run ~2 s above budget for every file including b361 (fixed start-up cost); I added a per-step guard so the loop stops early if steps are slow.
