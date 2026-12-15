# New families added while coding files_r1_part3

- teacher_hidden_target: the 16-d embedding of a masked view must also predict a wider intermediate-layer (hidden) latent of an EMA teacher encoder on the clean image (data2vec-style layer target), not only the 16-d output latent.

New components used (not families): batchnorm_bottleneck (non-affine BatchNorm on the probed 16-d code, stats re-estimated on clean inputs), pixel_knn_targets (neighbour pairs chosen by pixel-space distance), ema_knn_miner (EMA encoder used only to mine latent neighbours), larger_shift (shifts above 1 pixel), cosine_prediction_loss (prediction loss on unit-normalised latents).
