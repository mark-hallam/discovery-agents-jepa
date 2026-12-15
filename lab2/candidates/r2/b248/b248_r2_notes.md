# b248 round 2 notes

Assumption everyone takes for granted: the encoder's job is invariance to the hand-picked corruption (mask + 1px shift) of a single image, and a deep MLP is the right tool. If false, the 16 dims are spent on instance detail that a 10-shot probe cannot use, which is why linear PCA wins.

- c1: clean target (best r1 idea) plus mean latent of k=4 nearest neighbours as a second latent target, EMA encoder for neighbours and for the returned weights. Targets class-level structure directly.
- c2: learned linear path plus zero-init, heavily decayed nonlinear residual. Tests whether MLP capacity is what loses to PCA.
- c3: affine-warped (rotation, scale, shear) masked contexts predict the clean unwarped latent. Tests whether the nuisance set was too narrow.

Thrown away: replacing SIGReg (failed three times in r1); projector heads (all below baseline); complementary masks (0.718); test-time view averaging (b472 near baseline); conv encoder (too slow to tune blind on 8x8); output rescaling (probe standardises, so useless).

No accuracy was measured; only the 3 s smoke test was run.
