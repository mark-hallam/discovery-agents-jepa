# b252 round 2 notes

Round 1 showed two things. Clean targets (no train/test view mismatch) help: about 0.82 to 0.83. Neighbour-mean targets help more: 0.840 (b559 c2). So the direction is a latent that contracts onto class modes.

- c1 (diffusion map): builds on b559 c2. It uses a mutual-kNN graph with a 2-step random walk, which reaches further and cuts cross-class edges. The smoothing weight is annealed up, and it uses 3 views.
- c2 (Sinkhorn/OT): replaces SIGReg's isotropic-Gaussian prior with equipartitioned prototype codes. Masked views predict the clean latent's code. This tests whether a clustered sphere beats a Gaussian blob for a 10-shot probe. Risky: round 1's MCR2 sphere scored 0.687.
- c3 (deformation views): the shared assumption is that shift+mask are the right nuisances. Writer variation is affine and stroke-width variation, so c3 uses those views with clean targets.

Discarded:
- Wider encoder: no fundamental change.
- Predicting PCA coordinates: breaks rule 2 in spirit.
- Ridge predictor: scored 0.813 in round 1.
- Complementary-patch JEPA: scored 0.766 in round 1.
- Contrastive negatives: drifts away from JEPA.
- Test-time view averaging in encode: small gain, and it is not a training-method change.

Caveat: the smoke test takes about 6s on a 3s budget, and so does the baseline, so that looks like fixed startup overhead.
