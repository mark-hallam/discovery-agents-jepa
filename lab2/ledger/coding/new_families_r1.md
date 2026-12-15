# New families added in r1 part 1

- wide_latent_target: the 16-d code (via a predictor) must predict a wider hidden-layer latent (e.g. 256-d penultimate features or a dense token map) of a usually stop-gradient/EMA target encoder on the clean image, so the bottleneck carries more than view-invariant content.
- closed_form_predictor: the learned MLP predictor is replaced by a closed-form (ridge-regression) linear map re-solved on each batch and differentiated through, so the loss measures linear cross-view predictability.
- predictor_readout: training objective essentially unchanged, but encode() returns the predictor's output applied to the encoder embedding (conditional-mean / Wiener-style readout) instead of the raw encoder embedding.
# New families (r1 part 2)

- local_patch_targets: the global embedding of a masked image, plus a learned position code, predicts the latents of a jointly learned small patch encoder for every local patch of the full image (I-JEPA-style dense targets from a separate patch encoder).
- gaussian_mi_objective: MSE + SIGReg replaced by a Gaussian mutual-information ratio loss (log per-dimension residual variance of the latent prediction minus log-det of the target covariance), scale-free.
- hidden_layer_targets: the 16-d context embedding predicts the standardised wide hidden-layer activations (plus output) of an EMA target encoder on the clean image, not just its 16-d output (data2vec-style layer targets).
# New families added while coding files_r1_part3

- teacher_hidden_target: the 16-d embedding of a masked view must also predict a wider intermediate-layer (hidden) latent of an EMA teacher encoder on the clean image (data2vec-style layer target), not only the 16-d output latent.

New components used (not families): batchnorm_bottleneck (non-affine BatchNorm on the probed 16-d code, stats re-estimated on clean inputs), pixel_knn_targets (neighbour pairs chosen by pixel-space distance), ema_knn_miner (EMA encoder used only to mine latent neighbours), larger_shift (shifts above 1 pixel), cosine_prediction_loss (prediction loss on unit-normalised latents).
