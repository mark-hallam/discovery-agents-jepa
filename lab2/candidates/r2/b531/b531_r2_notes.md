# b531 round 2 notes

Assumption everyone takes for granted: that the embedding should be shaped like an isotropic Gaussian and that the only "nuisance" is occlusion plus integer shift. Round 1 showed the clean-image target (train on what the probe sees) is the strongest lever (0.843), so all three candidates keep it and change one other thing.

- c1: combination play. Clean target + light conv encoder + EMA weights (two best stepping stones) + shift-averaged test-time embedding. Conv width cut to 16/32 channels because one CPU thread only gets roughly 200 steps otherwise.
- c2: richer, class-preserving corruptions (small rotation, scale, shear, sub-pixel shift) as one context. PCA cannot be invariant to writer style; a learned encoder can, which is the most plausible way to beat it.
- c3: SIGReg forbids multimodal projections, i.e. clusters. Hand over from SIGReg to a variance-floor + decorrelation regulariser after a third of training.

Thrown away: nearest-neighbour targets (scored below clean target in r1), equivariant/action-conditioned predictors and complementary masks (both scored low), wider conv (too few steps in budget), raising SIGReg weight (no evidence it helps).

Sanity checks only (embedding std, effective rank, timing); no accuracy measured.
