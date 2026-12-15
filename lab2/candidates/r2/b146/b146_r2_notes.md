# b146 round 2 notes

Diagnosis: JEPA here keeps only what a masked fragment can infer and spreads it isotropically; PCA keeps detail and global structure. A 10-shot probe wants class-smooth, clusterable, detail-preserving codes.

Kept:
- c1 Diffusion-map JEPA: clean-target (best r1) plus clean-to-clean prediction along 1-2 step random walks on a shift-tolerant kNN graph. With SIGReg this approximates Laplacian eigenfunctions (label-propagation features). EMA weights in second half.
- c2 Optimal-transport codes: masked views predict the clean view's Sinkhorn-balanced prototype assignment, prototypes directly on the 16-d code (no projector, since r1 guillotine variants failed).
- c3 Reversed arrow: clean 16-d code must predict embeddings of many small fragments given mask and shift, forcing detail retention without pixel loss.

Thrown away:
- Test-time shift averaging (1-pixel shift is large at 8x8; unmeasurable risk).
- Rescaling dims by predictability (closed-form post-hoc fit, near rule 2).
- Coding-rate / projector variants (failed in r1).
- Tiny ViT patch-level I-JEPA (too slow for 30 s on one CPU thread).
- Multi-encoder ensembles (16-d cap makes them pointless).

Nothing was scored; only smoke tests were run.
