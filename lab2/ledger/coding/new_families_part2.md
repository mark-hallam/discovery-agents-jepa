# New families (r1 part 2)

- local_patch_targets: the global embedding of a masked image, plus a learned position code, predicts the latents of a jointly learned small patch encoder for every local patch of the full image (I-JEPA-style dense targets from a separate patch encoder).
- gaussian_mi_objective: MSE + SIGReg replaced by a Gaussian mutual-information ratio loss (log per-dimension residual variance of the latent prediction minus log-det of the target covariance), scale-free.
- hidden_layer_targets: the 16-d context embedding predicts the standardised wide hidden-layer activations (plus output) of an EMA target encoder on the clean image, not just its 16-d output (data2vec-style layer targets).
