# b689 round 2 notes

Assumption everyone takes for granted: the nuisances worth being invariant to are the ones the baseline's views happen to produce (1-px shift, missing patches), and the encoder/embedding pipeline stays as given. Round 1 showed the clean-target trick (contexts predict the latent of the clean image the probe sees) is the single big win (0.84), so all three candidates keep it and challenge a different assumption on top.

- c1: real handwriting nuisances are slant, rotation, size and shear. Contexts are affine-warped plus masked views; target is the clean latent.
- c2: the encoder need not be deep. PCA wins through linearity in a 10-shot regime; a learned linear map plus a gated small MLP residual lets JEPA pick predictable directions without overfitting nonlinearity.
- c3: the embedding of an image is the mean latent over its 9-shift orbit, used as target, regularised, and returned by encode().

Thrown away: neighbour targets (round 1 gave only 0.82-0.84, noisy early neighbours); projector-space losses (all scored badly in round 1); replacing SIGReg with covariance-only regularisers (scored badly); complementary-mask views (0.72). Rescaling embeddings is pointless because the probe standardises.
