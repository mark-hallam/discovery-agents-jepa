# b924 r1 notes

Assumption questioned: "both views must be corrupted, and the encoder is probed on inputs (clean, unmasked) it never trained on". Also: the baseline stops at 1,500 steps with a slow per-sample mask loop, so all three vectorise masking, train on elapsed time (82% of budget) and use a cosine schedule.

- c1: masked contexts predict the embedding of the clean image; SIGReg on the clean embeddings. Removes the train/test mismatch.
- c2: tool from classical handwriting recognition (Simard tangent distance): small affine warps plus intensity jitter as views; Polyak weight averaging from stochastic approximation.
- c3: complementary halves sharing no pixels; a mask-conditioned predictor predicts the other half and the whole. Spatial prediction, not augmentation invariance.

Thrown away:
- Nearest-neighbour positives (NNCLR): arguably not predicting a view of the same input.
- Wide projection head with 16-d bottleneck: risk of dimensional collapse in the probed layer.
- Test-time averaging over shifted copies: likely blurs the embedding.
- EMA target encoder with stop-gradient: SIGReg already prevents collapse; adds lag in a 30 s budget.
- Conv/patch-token encoder: too slow on one CPU thread for the gain.
- Tuning lam or width alone: not a fundamental change.

Nothing was scored; only smoke tests were run (all OK). Fixed ~3 s first-call overhead observed; at 30 s budget total should be ~28 s.
