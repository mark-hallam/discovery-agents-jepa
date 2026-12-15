# b390 round 2 notes

Round 1 lesson: the gains came from (a) a clean target that matches what encode() sees and (b) pulling neighbours together (mean-shift, 0.840). Nobody changed the view family itself or the encoder's inductive bias, and those are where PCA-16 is weakest.

- c1 (views): handwriting nuisance model from OCR practice. Small affine warps, stroke thickness via dilation/erosion and contrast jitter, so the latent ignores writer style. Contexts predict the clean latent. This is my strongest bet.
- c2 (target): Rao-Blackwellisation. Targets and the probed embedding are averaged over all 9 shifts, which gives a low-variance, shift-invariant target. Combined with the top-scoring kNN mean-shift target.
- c3 (architecture): tiny CNN (translation-equivariance prior) plus a learned linear skip from pixels, so the model contains a linear, PCA-like solution and adds nonlinear features on top. It was shrunk to about 18 ms per step to keep about 1,300 steps.

Discarded: MNF/SNR-ordered rotation of the embedding (a closed-form fit on X, so a rule risk); per-dimension scaling (meaningless under rotation-invariant SIGReg); shift-conditioned predictor (works against the invariance the probe needs); masking curriculum and more views per step (small tweaks); a further coding-rate regulariser (failed in round 1).
