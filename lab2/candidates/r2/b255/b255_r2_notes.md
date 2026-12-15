# b255 round 2 notes

The best archive results (0.843 to 0.859) share one move: masked, shifted context views predict the clean image's embedding, so the probed input is in-distribution. All three candidates keep that base and change one other thing.

- c1 (views): replaces the 1-pixel shift with small random affine warps (rotation, scale, shear, sub-pixel shift). Handwriting variation is mostly deformation, so the encoder should learn invariance to what actually varies within a class.
- c2 (objective/data-use): adds cross-image prediction toward mutual k-nearest neighbours in latent space. Mutual kNN is stricter than plain kNN (b456_c3, b787_c3), which should cut wrong-class pairs. It is ramped in after a warm-up.
- c3 (target-encoder): uses an EMA teacher averaged over all 9 shifts as the target, and encode() returns that same quantity. Prediction target and probed embedding are identical, low-variance and averaged over position.

Discarded: conv encoders (scored badly in round 1), expansion projectors (0.67), transformation-conditioned predictors (0.65), bigger widths (time-bound), and a VICReg swap (b175_c3 already covers it).

Timing: on a loaded machine the first call adds about 0.6 s of torch warm-up. Training stops at 0.78 to 0.8 of the budget.
