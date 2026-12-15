# b559 round 2 notes

The probe standardises each dimension, so PCA-16 is really whitened PCA; beating it needs better content, not better scaling. Round 1 says targets that pull neighbours together (mean-shift, 0.840) and clean-image targets (0.834) help most.

- c1 (architecture): assumption questioned is that the encoder must be a deep MLP. Linear path plus a gated residual MLP, so linear JEPA (CCA-like cross-view directions) is the starting point and nonlinearity is added on top. Training is the round-1 mean-shift recipe.
- c2 (views): masking plus a 1-px shift is a weak nuisance for digits. Affine warps and stroke dilation/erosion (mathematical morphology) as context views, clean EMA target, shift-pooled encode.
- c3 (objective): Sinkhorn optimal-transport balanced prototype codes as an extra latent target, to make clustered structure.

Discarded: latent-mixup linearity (pushes the encoder toward a linear PCA-like map, which removes the nonlinear gain); nested/ordered dims (scaling is erased by the StandardScaler); wider expander space (r1_c3 was weak); test-time augmentation on its own (a small gain, not fundamental, so it is folded into c2).
