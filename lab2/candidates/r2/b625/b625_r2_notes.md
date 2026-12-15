# b625 round 2 notes

The round 1 gains look roughly additive and come from three separate places: the regulariser (coding rate +0.08 over baseline), the target (clean image or neighbour, +0.05 to +0.065) and the encoder's capacity (linear plus correction, +0.055). SIGReg is the common anomaly: it forces a Gaussian shape on what should be 10 clusters. So I kept the coding rate as the backbone and paired it with a different second mechanism in each candidate.

- c1: coding rate plus a clean-image target. Masked views (3-8 drops) predict the clean latent, and the coding rate is weighted onto the clean latents the probe sees.
- c2: coding rate plus kin targets (latent nearest neighbours, ramped in after 25% of training).
- c3: coding rate plus the perturbation encoder (linear plus zero-init MLP correction) and a linear predictor. This is close to a learned CCA.

Discarded: annealing eps (a schedule tweak), SWA weight averaging (small effect), test-time averaging over shifts (scored 0.81 in r1), affine warps (weak in r1), MCR2 with pseudo-clusters (too much machinery for 30 s).

Fix: t0 now starts at the top of train(). About 2.5 s of one-off torch start-up time was running outside the timer.
