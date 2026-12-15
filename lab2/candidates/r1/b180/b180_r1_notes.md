# b180 r1 notes

Diagnosis: the baseline trains only on masked, shifted views but is probed on clean images, forces the 16-d code itself to be invariant and Gaussian, and stops at 1500 steps with a slow per-sample mask loop.

Shared changes: vectorised per-sample shift and masking, no step cap (time-driven loop at 0.85 of budget), warmup plus cosine LR.

- c1: masked views predict an EMA teacher's embedding of the clean image. Aligns target with the test-time input.
- c2: complementary masks. Context and target share no pixels, with a mask-conditioned predictor, plus a full-image target. Forces shape-level content.
- c3: 64-d projector head, 4 views predicting the mean latent, SIGReg in projector space, light SIGReg on the 16-d code.

Considered and dropped: standardising outputs with train-set statistics (too close to the whitening rule); VICReg variance/covariance in place of SIGReg (felt like a setting change, not a new idea); conv encoder (step-time risk on one thread); output BatchNorm; pixel-level auxiliary losses (forbidden).

Untested: no accuracy was measured, per the rules. Only smoke tests and timing on random data. c3's light 16-d regulariser weight (0.01) is a guess and is the most likely point of failure.
