# b369 round 2 notes

All three build on the group's best r1 result (b369_r1_c1, masked-to-clean, 0.843), since the gap to PCA-16 (0.867) is small and that recipe already fixes the train/probe input mismatch.

- c1: shift-ensemble readout. The predictor regressed onto clean targets at random 1-px shifts, so averaging encode() over all 9 shifts reads out the mean of that target distribution and removes position jitter from the embedding. Cheap, no change to training.
- c2: affine-deformed contexts (rotation, scale, shear, sub-pixel shift) before masking, clean target. Handwriting variation is mostly small affine change; predicting the clean latent from a distorted part should cluster classes more tightly.
- c3: EMA teacher plus masked-to-clean, the two best r1 directions combined; target ramps from online to EMA, EMA encoder is returned.

Thrown away: more nearest-neighbour latent targets (r1 results flat at 0.80-0.82), CNN encoders (all r1 CNNs scored lower), wider prediction latents (0.588), transformation-conditioned predictors (0.626).

Smoke times run 3.8-6.7s for a 3s budget on a loaded machine, and r1_c1 shows the same fixed overhead. The 0.85 time margin should hold at 30s.
