# b814 round 2 notes

All three build on the best r1 result (b369 c1, masked-to-clean, 0.843): heavily masked, shifted contexts predict the latent of an unmasked view, so training matches the clean inputs the probe sees. Each adds one different lever:

- c1 (views): small random affine warps (rotation, scale, shear, sub-pixel shift) on the contexts. Handwriting varies by small deformations. PCA cannot be invariant to these, but a learned latent can.
- c2 (target and encode): the target is the centroid of 3 shifted clean latents, and encode() averages over all 9 one-pixel shifts. This gives a denoised, shift-pooled feature with no extra parameters.
- c3 (objective): latent mixup. A masked view of a pixel blend predicts the same blend of the clean latents, which pushes toward a locally linear latent that suits a linear probe.

Timing fix in all three: t0 now starts at the top of train() (first-call torch init took about 2 s under load), and the loop stops early if the next step would overrun.

Discarded: patch-token I-JEPA (too slow to build in 15 min), CNN encoders (scored low in r1), neighbour-latent targets (scored lower than masked-to-clean), and wide-target prediction (0.815).
