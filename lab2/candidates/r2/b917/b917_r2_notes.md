# b917 round 2 notes

Assumption everyone takes for granted: that the round-1 winner (contexts predict the CLEAN image's embedding, 0.843) only needs better corruption of the same kind. I kept clean-target as the base and questioned three other things.

- c1 (views): the nuisance is masking + 1-px shift. For digits the real nuisance is writer style (slant, size, stroke width), which PCA cannot remove. Contexts get random affine warps and thickness jitter, with lighter masking.
- c2 (architecture): the bar is a linear 16-d map, yet the encoder has no linear path. A learned linear pixel path plus a gated MLP correction, and an EMA of the weights for encode().
- c3 (data-use): self-prediction never pulls same-digit images together. Masked views of MUTUAL latent nearest neighbours also predict this image's clean embedding; mutuality filters wrong pairs (round-1 non-mutual NN gave +0.03 alone).

Considered and dropped: test-time averaging over shifts (small gain, likely); lowering SIGReg weight (probe standardises, so isotropy is not the issue); an anisotropic SIGReg target (StandardScaler in the probe erases scale); complementary-partition views (scored 0.68 in round 1); relative-shift-conditioned predictor (0.66 to 0.76).
