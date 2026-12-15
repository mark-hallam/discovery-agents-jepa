# b641 r1 notes

Diagnosis: a 10-shot probe rewards tight class clusters; the baseline only learns invariance to shift and masking, which PCA nearly gets for free.

Kept:
- c1 (assumption: "target must be a view of the same image"). After warm-up, half of targets are views of latent nearest neighbours; kNN graph rebuilt from the encoder itself. Risk: early wrong neighbours merge classes.
- c2 (tool: ensemble averaging, signal processing). Four views at mixed mask ratios predict a detached weighted centroid; encode() averages the learned encoder over 9 shifts.
- c3 (tool: action-conditioned world model, control; assumption: "invariance is the goal"). EMA teacher on unmasked image, predictor told the relative shift, so position information may survive.

All three: vectorised per-sample shifts and masks, time-based cosine LR, no 1500-step cap (uses about 82% of budget).

Thrown away: patch-token I-JEPA (too slow for an MLP in 30 s); wide 64-d latent with learned 16-d bottleneck (too close to a learned PCA, rule-2 risk); pixel-space kNN bootstrap (leans on closed-form data structure); swapping SIGReg for VICReg (a setting, not an idea); rotation/scale views (8x8 too coarse); tuning lambda only.

Untested: no accuracy measured, by rule. Smoke tests pass; about 3 s fixed torch start-up overhead seen in the smoke run, also present in the baseline.
