# b799 round 2 notes

Starting point: my r1 c1 (0.859), clean-target JEPA. The key gain in round 1 was making the probed input (the clean image) the prediction target and the SIGReg-shaped embedding. All three candidates keep that core and change one thing each.

- c1: add a second, I-JEPA-style target (EMA encoder's embedding of the hidden complementary patches), taken from b175 c3 (0.849). The two best round-1 ideas were never combined.
- c2: marginalise over shift. Target and readout are both the mean clean embedding over all 9 one-pixel shifts. This lowers the variance of the probed vector and keeps training and probing consistent. Uses batch 128 to pay for the 9x target cost.
- c3: linear skip path in the encoder plus a small-init MLP residual. PCA-16 shows that a linear 16-d map is already strong, so this makes that solution easy for the JEPA to reach.

All three now start the timer at the top of train(); the first call carries about 2 s of torch warm-up.

Discarded: conv encoders (scored badly in r1); expansion projector (0.67); transformation-conditioned predictor (0.65); a larger SIGReg weight to whiten more (whitening may hurt 10-shot logistic regression); kNN-neighbour targets (did not beat clean-target).
