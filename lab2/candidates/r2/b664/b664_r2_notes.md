# b664 round 2 notes

Base: the best round-1 recipe (masked, shifted contexts predict the CLEAN image latent; SIGReg on clean latents; vectorised views; cosine LR). Each candidate attacks a different reason a linear PCA-16 still wins.

- c1 (architecture): the gap may come from needless nonlinearity. Linear highway encoder plus gated residual MLP, near-linear predictor.
- c2 (regularizer): isotropic SIGReg forces 16 equally loud dims, including noise. Fixed power-law variance prior (as in V1 and PCA spectra) via SIGReg on z/s.
- c3 (objective): enforce superposition. A blend of predicted latents of two masked images must predict the latent of the clean pixel blend, so the code becomes near-linear in pixel space.

Discarded: shift-orbit pooled encoder (round-1 orbit-average target scored only 0.810, and it costs 9x compute); EMA teacher (0.812, slower); 64-d projector above the 16-d code (all near 0.75-0.79); coding-rate regulariser (0.755); structured half-image masks (only a setting change); merging clean-target with kNN targets (a combination, not a new idea).

Timing: the first optimiser step costs about 3.5 s of one-off torch warm-up, so the loop uses 0.8 of the budget (about 27.5 s total at 30 s). I checked this with two short direct train() calls at 1 s and 3 s budgets (timing only, no accuracy measured) on top of the smoke test.
