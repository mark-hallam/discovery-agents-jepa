# b773 r1 notes

Diagnosis of the baseline: (1) the per-sample masking loop is slow and steps are capped at 1500, so most of the 30 s is unused; (2) the encoder never sees an unmasked image in training, yet encode() feeds only unmasked ones; (3) augmentation-only invariance does not link different writers' versions of one digit, which matters for a 10-shot probe.

All three share a vectorised make_view (per-sample shifts) and a time-based cosine LR.

- c1: multi-view centre prediction, 2 unmasked global views plus 4 heavily masked local views.
- c2: EMA target encoder on the full image, online encoder on half-masked input; encode() uses the EMA encoder.
- c3: also predict the latent of a nearest neighbour mined in the learned embedding space.

Considered and dropped: patch-token transformer with per-patch latent targets (too slow and risky on one CPU thread in 15 min); VICReg/Barlow replacing SIGReg (less in the LeJEPA spirit, unclear gain); L2-normalised output (may hurt the linear probe scale); a much wider encoder (few-label probe is the bottleneck, not capacity).

Nothing was scored: only the 3 s smoke test was run, so all expected gains are untested hypotheses.
