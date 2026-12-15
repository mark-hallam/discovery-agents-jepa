# b464 r1 notes

Thought experiment: the ideal embedding is invariant to writer geometry, shift and occlusion, and distinguishes stroke topology. The baseline only enforces shift/mask invariance, and it trains on masked inputs but is probed on unmasked ones.

Kept:
- c1: drop "both views are the same image". Target is a mutual nearest neighbour's latent (after warm-up), so invariance covers between-writer variation.
- c2: remove the train/test contradiction. Masked contexts predict the clean whole-image latent; SIGReg on clean latents.
- c3: affine-deformation views (tangent-distance idea from handwriting recognition) as the symmetry group.

Shared plumbing in all three (confound, stated openly): vectorised per-sample shift/mask, no 1500-step cap, cosine LR over 80% of the time budget.

Thrown away:
- Shift-equivariant predictor conditioned on the shift: probe wants invariance, not equivariance.
- SwAV/Sinkhorn prototype codes: arguably no longer latent regression; rule 1 risk.
- Replacing the isotropic Gaussian target with a mixture: needs cluster count, fragile untested.
- Per-patch token encoder with dense latent prediction: too much untested machinery for 15 minutes.
- EMA target encoder: SIGReg already prevents collapse; adds nothing fundamental.
- Bigger encoder / tuning lam: settings, not ideas.

Nothing was evaluated for accuracy; only smoke tests were run.
