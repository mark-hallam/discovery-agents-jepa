# b437 r1 notes

Law: the optimal predictor is E[z_target | z_context], so the loss is the conditional variance of the latent. Under SIGReg (unit variance, isotropic) the encoder keeps the 16 features with highest cross-view correlation rho_i. Two symptoms follow. (1) Light corruption makes rho_i close to 1 for nearly every feature, so the choice of 16 is unconstrained and arbitrary: below PCA. (2) Whitening gives unreliable directions the same scale as reliable ones, which hurts a 10-shot probe.

- c1: Wiener readout. encode = pred(enc(x)), the learned conditional mean, shrinking each direction by rho_i.
- c2: part-to-whole. Predict the clean image latent from a 25-75% masked view: spreads the rho spectrum, and trains on the test-time input.
- c3: diffusion-map view. Target is the clean latent of a learned-latent nearest neighbour, so low conditional variance means cluster identity.

All three: vectorised views, no 1500-step cap, time-based cosine LR.

Discarded: explicit CCA rotation and scaling of the embedding (too close to a fitted closed-form projection, rule 2); pixel-space kNN positives (same worry); transformation-conditioned predictor (keeps shift information the probe does not need); covariance-only regulariser; K-view averaged targets (only variance reduction).

Nothing was scored; only the 3-second smoke test was run.
