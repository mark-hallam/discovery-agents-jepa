# b161 round 2 notes

Assumption everyone takes for granted: the two views are mask+shift corruptions of the same image, and the latent should be Gaussian. Round 1 showed the Gaussian part is false here (second-moment regularizer scored 0.920), so all three candidates keep that regularizer and its fast vectorised loop, and each questions a different remaining assumption.

- c1: views are only mask + integer shift. Replaced with small random affine deformations (rotation, shear, scale, sub-pixel shift) plus masking, the real nuisance factors of handwriting.
- c2: the target must be the same image. Mutual latent nearest neighbours become targets half the time after warmup. This scored about 0.82 under SIGReg, but SIGReg fights clustering; without it the idea may finally pay.
- c3: both views are corrupted. Clean target plus two heavily masked contexts (0.84 in round 1 under SIGReg), now with the moment regularizer.

Thrown away: EMA or centroid targets (0.748 in round 1), projector head (0.720), complementary views (0.67 to 0.82), a predictor conditioned on the transform (keeps nuisance information in the latent, wrong direction for a probe), and identity predictor (weakens the JEPA claim).

Nothing here was scored by me; only smoke tests were run.
