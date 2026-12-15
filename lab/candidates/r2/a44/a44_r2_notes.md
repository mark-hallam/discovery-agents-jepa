# a44 round 2 notes

Round 1 says one thing clearly: the winners all predict the latent of the clean, unshifted image (the exact probe-time input). So all three candidates keep that clean target, add cosine LR and multiple vectorised context views, and each tests one different idea on top.

- c1 (views/data-use): digit nuisance augmentation on the context side (affine warps, stroke thickness, patch drop). Bet: PCA spends dims on pose and stroke variance; making those unpredictable from context removes them from the code.
- c2 (masking/objective): I-JEPA contiguous block masks with a mask-conditioned predictor, which predicts both the clean latent and the cut-out block's latent. Bet: shape-level part prediction beats random-patch prediction.
- c3 (optimisation/other): variance reduction: EMA encoder weights plus shift-averaged embeddings at encode time.

Discarded: anisotropic SIGReg target to mimic the PCA spectrum (the probe uses StandardScaler, so per-dim scale has no effect); a 64-d expander (a25_c3 scored low); conv encoders (both scored low in round 1); mixing images across samples (not a view of one input, so it is unclear whether it counts as a JEPA).
