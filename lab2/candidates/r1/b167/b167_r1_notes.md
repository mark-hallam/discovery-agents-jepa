# b167 r1 notes

Observations: baseline never sees an unmasked image yet is probed on clean ones; it stops at 1500 steps; invariance to mask and shift deletes detail PCA keeps; the 10-shot probe rewards class-level, not instance-level, structure.

Kept (each changes what is selected for):
- c1 kin prediction: after warm-up, predict the latent of a mutual nearest neighbour (other image), from kin selection in biology. Risk: early wrong neighbours merge classes (mutual-kNN filter, 30% self-pairs).
- c2 wide-target bottleneck: 16-d code of a masked view predicts an EMA target encoder's 256-d hidden plus 16-d latents of the clean image (rate-distortion view). Risk: target drift.
- c3 transformation-conditioned predictor: predictor receives relative shift and target mask, so the encoder can be equivariant and keep position detail (world-model/control analogy).

All three: vectorised masks, per-sample shifts, time-based cosine LR over 82% of budget, no step cap.

Thrown away: tuning lambda or learning rate (pushes harder, selects the same thing); VICReg swap for SIGReg (same pressure); SwAV prototypes (close to c1, k-means flavour near rule 2); per-patch conv I-JEPA (too slow to trust on one CPU thread); bigger encoder (not the bottleneck).

Not measured: no accuracy was run; only smoke tests (all OK). Fixed first-call overhead about 2s.
