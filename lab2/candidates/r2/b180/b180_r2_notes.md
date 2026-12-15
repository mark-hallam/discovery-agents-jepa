# b180 round 2 notes

Starting point: my r1_c1 (clean-target EMA JEPA, 0.844), the best in the group. Clean targets clearly help; neighbour and projector ideas did not, but they were built on the weaker symmetric baseline.

- c1: adds cross-image latent prediction with fixed, shift-invariant pixel k-NN neighbours (mutual neighbours weighted up). Round-1 neighbour variants mined in a learned space that is noisy early; pixel neighbours of digits are nearly always same-class from step 0, so this should tighten class clusters, which is what a 10-shot probe needs.
- c2: richer context views (rotation, scale, shear, sub-pixel translation, intensity jitter) predicting the canonical clean latent. Tests whether the weak 1-pixel-shift augmentation is the bottleneck.
- c3: no task change; lower-variance training (batch 512, pre-norm residual encoder), and encode() uses the EMA teacher averaged over 9 shifts.

Thrown away: conv encoder (0.729 in r1, too slow on one thread); projector heads (0.72 to 0.79); equivariant, shift-conditioned predictor (keeps position information, but invariance seems more useful for classification); latent-mined neighbours with a memory bank (already tried, 0.80 to 0.82); replacing SIGReg with a variance-covariance term (untestable without a probe, risky).

Nothing was scored by me; only the smoke test was run.
