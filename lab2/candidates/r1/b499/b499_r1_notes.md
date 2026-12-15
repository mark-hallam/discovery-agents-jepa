# b499 r1 notes

Assumptions taken for granted, and what if each is false:

1. "Both views are corrupted." False at test time: encode() sees a clean, unshifted, fully visible image the encoder never trained on. c1 makes the clean image the prediction target for two masked, shifted contexts.
2. "Embeddings should be an isotropic Gaussian." A 10-shot probe wants tight, multi-modal clusters; SIGReg penalises exactly that shape. c2 swaps SIGReg for a second-moment-only regulariser (variance hinge + decorrelation).
3. "The views share content, so the predictor only learns invariance." c3 uses complementary patch sets and tells the predictor the target's patch map and relative shift, so it must infer unseen content; the full image is one more target.

All three: vectorised per-sample shifts and masks, no 1500-step cap, time-based cosine LR, stop at 0.8 of budget (a ~3s first-call overhead was seen on a loaded machine).

Thrown away: EMA target encoder (slow to pay off in 30s); wide projector head before the loss (leaves the 16-d output unregularised); nearest-neighbour latent targets (risky early in training); conv encoder (step cost on one thread); lower lam alone (a setting, not an idea).

Nothing was scored; only the smoke test was run.
