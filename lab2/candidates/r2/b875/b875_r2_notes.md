# b875 round 2 notes

Base: b336_c3 (0.869) is the only objective already at PCA level; its second-moment regulariser plus Sinkhorn prototypes lets embeddings be multimodal. Each candidate adds one fundamentally different change to it.

- c1 (views): clean-target asymmetric JEPA (b962_c1, 0.836, was the best single fix to the baseline). Two variably masked contexts predict the latent and prototype code of the clean image, the input encode() actually sees.
- c2 (data-use): latent kNN neighbour targets (my r1 c2, 0.827): graph diffusion along the data manifold, now with balanced prototypes to stop neighbour-pulling from merging clusters.
- c3 (architecture): under a whitening constraint a linear JEPA encoder is CCA between views, close to PCA. Linear path plus small-init residual MLP starts at that solution and adds nonlinear corrections.

Thrown away: exact shift-orbit averaging (my r1 c1 scored 0.703; zero-padding breaks the group, and 9x cost cuts steps); Cholesky whitening (r1 c3, 0.773, unstable); Rao-Blackwellised multi-view targets (0.74 in two groups); equivariant predictor (0.70); EMA wide targets (no clear gain). Smoke timings were noisy (machine load); loops are time-based with a 20% margin.
