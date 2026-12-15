# b593 round 2 notes

Base: the best r1 stepping stone (b913_c2, 0.856): masked+shifted context predicts a CLEAN target, mixed with a mutual latent-kNN target after warm-up. Each candidate changes one fundamental thing on that base.

- c1, invariant theory (Reynolds operator): the code is the encoder averaged over the 9-shift orbit, so shift invariance is exact rather than learned. That frees the 16 dims for shape.
- c2, linearity prior: PCA wins, so the manifold is nearly linear. I added a learned linear path plus a gated nonlinear residual, and an interpolation-consistency latent prediction (mixup of pixels vs. mixup of latents).
- c3, graph signal processing: the target is a heat-kernel low-pass filter over a self-tuning kNN graph, built from a memory bank of clean embeddings. It replaces the noisy single-neighbour swap.

Timing: the AdamW first-call import costs about 2 s before the baseline's t0. All three start the clock at the top of train().

Discarded:
- Embedding rescaling. The probe uses StandardScaler, so it does nothing.
- Sinkhorn codes, which already failed in r1.
- Full-batch SIGReg. It is too slow on 1 CPU thread.
- Wider projector. Similar to b868_c2 (0.817).
- Coding-rate regulariser. It scored 0.679.
- Snapshot ensembles. They are only a smoothing trick.
- Elastic warps. Affine warps scored 0.814.
