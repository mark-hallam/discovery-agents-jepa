# a43 round 2 notes

Round 1 showed the gains are small and additive: using the whole wall-clock budget (0.82), encode-time shift averaging (0.82), clean-view targets (0.82). Multi-view mean targets hurt badly (~0.71), and my own checkpoint-selection run hurt (0.77), so I dropped both lines.

- c1 stacks the drills that each helped once: patient warmup+cosine training to ~82% of budget, EMA encoder, clean-view target with masking ramped 2 to 6 patches, and 9-shift averaging at encode time.
- c2 targets the regularizer. SIGReg pushes every projection toward a unimodal Gaussian, which may flatten digit clusters. Its weight tapers 0.10 to 0.01, and an effective-rank monitor on a fixed clean batch raises it again if the embedding starts to shrink (the overtraining guard).
- c3 makes the view drills harder and more varied: per-sample affine warps (rotation, scale, sub-pixel shift) plus contrast jitter, ramped up over training. PCA is not invariant to slant or size, so this is where a JEPA could gain an edge.

Considered and dropped: a bigger full-dataset batch (too few steps in 30 s), a predictor conditioned on the shift (keeps nuisance in the code), and lowering lambda with no guard (collapse risk).
