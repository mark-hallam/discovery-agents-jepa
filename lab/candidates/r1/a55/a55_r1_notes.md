# a55 r1 notes

Baseline waste: a per-sample Python mask loop, a 1500-step cap, one shift per batch, and training never sees the clean input that encode() uses. All three candidates vectorize views, shift per sample, drop the cap, use cosine LR, and start the clock at the top of train().

- c1 (objective): 3 masked context views predict the stop-grad embedding of the clean image, which aligns the target with what is probed.
- c2 (predictor): the predictor gets both views' patch masks and shifts (I-JEPA style), with 6 of 16 patches dropped, so the encoder must keep part and position information.
- c3 (architecture): a linear skip to the embedding plus a small scaled residual MLP, with an EMA-averaged encoder at encode time. The aim is a PCA-like, augmentation-robust projection that overfits less.

Discarded: a pixel decoder as an auxiliary loss (breaks rule 1); PCA initialisation (breaks rule 2); bigger encoders (too little data); tuning SIGReg lambda alone (only a setting); elastic or rotation augmentation (slow, and a risk to 6 vs 9).
