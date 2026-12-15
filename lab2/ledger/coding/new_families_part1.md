# New families added in r1 part 1

- wide_latent_target: the 16-d code (via a predictor) must predict a wider hidden-layer latent (e.g. 256-d penultimate features or a dense token map) of a usually stop-gradient/EMA target encoder on the clean image, so the bottleneck carries more than view-invariant content.
- closed_form_predictor: the learned MLP predictor is replaced by a closed-form (ridge-regression) linear map re-solved on each batch and differentiated through, so the loss measures linear cross-view predictability.
- predictor_readout: training objective essentially unchanged, but encode() returns the predictor's output applied to the encoder embedding (conditional-mean / Wiener-style readout) instead of the raw encoder embedding.
