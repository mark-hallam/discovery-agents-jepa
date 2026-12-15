# a18 r1 notes

Hidden structure: digit identity is unchanged by small translations, small affine/elastic distortions and ink intensity; the probe is linear with 10 labels/class, so low-variance, stable directions matter more than capacity.

Kept:
- c1: shift invariance by construction (Reynolds operator: average an MLP over all 9 one-pixel shifts) instead of hoping the JEPA learns it.
- c2: assumption questioned: "the encoder must be deep". Near-linear encoder + exact batch whitening + linear predictor turns JEPA into a CCA-style objective (most cross-view-predictable directions, not max-variance as in PCA). A variance anchor fixes output scale because whitening is scale-blind.
- c3: assumption questioned: "views are random patch masks". Use OCR-style elastic/affine views and predict the clean full-image latent (the exact encode-time input), removing train/test mismatch.

All three vectorise per-sample views, drop the 1500-step cap and use a time-based cosine LR.

Thrown away: EMA target encoder (little gain at this scale), transform-conditioned equivariant predictor (probe wants invariance), test-time whitening of embeddings (violates rule 2), larger embeddings (rule 5), Fourier/scattering front end (closed-form features, risky under rule 2).

Note: first train() call has ~3 s of torch warm-up; machine was heavily loaded during smoke tests.
