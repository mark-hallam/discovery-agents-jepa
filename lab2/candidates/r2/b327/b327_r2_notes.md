# b327 round 2 notes

Round 1 showed one clear signal: predicting the embedding of the CLEAN image (the test-time input) from masked contexts lifts 0.80 to about 0.83. Projector/conv and kNN-target ideas did not help. So all three build on clean-target prediction and attack a different bottleneck each.

- c1, richer target: a 16-d latent predicting another 16-d latent keeps only what is invariant. Making the 16-d code predict the EMA target's 512-d standardised hidden features of the clean image pushes it to keep more information, like a nonlinear PCA in latent space. It is still latent prediction, not pixels.
- c2, lower-noise target and test-time embedding: average the clean embedding over all 9 one-pixel shifts. Use it as the target and as the encode() output.
- c3, mask-conditioned block prediction (I-JEPA style): from a contiguous block, predict the complement, another block and the whole image. This forces whole-digit content into 16 dims.

Discarded ideas:
- Conv encoders, which scored low in round 1.
- kNN targets, which never beat the clean-target runs.
- Pure hyperparameter tweaks such as the SIGReg weight, which do not count as distinct ideas.
- Larger embeddings with a 16-d readout, which risk breaking rule 5.

Smoke runs take about 6 s for the 3 s budget. The baseline takes the same, so the extra time is fixed start-up overhead.
