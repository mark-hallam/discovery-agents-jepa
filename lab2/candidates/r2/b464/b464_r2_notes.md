# b464 round 2 notes

Principle: the probe sees clean images and needs 10 separable clusters. Round 1 says two things help: (a) dropping SIGReg's isotropic-Gaussian assumption (coding rate, 0.877) and (b) making the clean image part of training (clean / neighbour targets, 0.84-0.86). All three candidates sit on the coding-rate regulariser and change one fundamental thing each.

- c1: clean-image latent is the prediction target from 2 heavily masked contexts; coding rate applied to clean latents (regularise what the probe sees). Half-weight view-to-view term kept.
- c2: coding rate + latent kNN "kin" targets. Under SIGReg, neighbour targets were undone by the isotropy pull; coding rate lets clusters tighten.
- c3: linear-plus-small-correction encoder, linear predictor, coding rate: a learned CCA across augmentations, the direct competitor to PCA's variance criterion.

Thrown away: annealing eps (deterministic annealing), likely a tuning knob not a principle; full MCR^2 with kNN groups (too close to clustering features); test-time averaging over views (b223 c2 scored low); complementary zero-overlap views (0.713); affine-warp views (my 0.815).

Timing: smoke shows ~2-3 s fixed first-call overhead under machine load (load avg ~18); the loop stops at 0.85 of budget.
