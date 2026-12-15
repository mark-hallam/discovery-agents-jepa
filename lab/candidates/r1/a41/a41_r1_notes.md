# a41 r1 notes

Approach: give the baseline better growing conditions rather than force a big redesign.

- c1 (optimisation): the baseline stops at 1500 steps and ends at full LR. c1 uses about 80% of the budget, vectorised per-sample views (more and more varied steps), warmup plus cosine decay on wall-clock, and encodes with an EMA of the encoder so the final embedding is a settled average.
- c2 (views/objective): 4 views per image; the predictor maps each view to the mean latent of the other views. A lower-variance target should give more invariant features.
- c3 (masking/data-use): encode() feeds an unmasked image, which training never shows. c3 makes one view clean (shifted, unmasked) and grows the other view's masking from 2 to 6 patches over training.

All loops have a step-time margin. Smoke times were noisy (machine load about 13 on 4 cores, first-call torch warmup), but they stayed under budget at 8 s.

Discarded: a wider hidden embedding with a 16-d readout (adds nothing the probe can use); a raised SIGReg weight (a blind guess with no signal); a pixel decoder (breaks rule 1); a whitening head (breaks rule 2).
