# Notes

Reading of round 1: two things helped. Discrete optimal-transport targets (0.878) and predicting the clean image that encode() actually sees (0.84 cluster). Neighbour targets and richer augmentations did not.

Kept:
- c1: Sinkhorn codes taken from the clean image, predicted by three masked views of rising difficulty. Merges the two winning signals; separate BatchNorm for clean inputs so encode() matches training.
- c2: assumption questioned: prediction must happen in the probed 16-d space. An error-correcting-code style expander lifts 16-d to 96-d; prediction and SIGReg act there, so the bottleneck is free to stay clustered.
- c3: assumption questioned: a JEPA should only learn invariances. PCA wins by being linear and lossless, so a mixup/superposition term asks a blended input to predict the blended clean latents.

Thrown away:
- More neighbour-graph targets: five round-1 variants all landed at 0.82 to 0.84.
- Conv encoder with shift averaging: 0.826, costs steps.
- Coding-rate regulariser: tried twice, 0.76 to 0.82.
- Hyperbolic latents, latent diffusion: too slow to tune.
- Encode-time augmentation alone: a setting, not an idea.

Untested risks: c2 may under-use the bottleneck; c3's linear term may pull toward a whitened linear map.
