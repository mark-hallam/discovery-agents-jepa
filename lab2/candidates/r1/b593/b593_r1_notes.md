# b593 r1 notes

Generated about ten ideas, kept three that change something structural.

Kept:
- c1: assumption "target is the same image" is false-able. Predict the EMA embedding of a latent nearest neighbour (manifold/label-propagation tool), with clean targets. Risk: early wrong neighbours merge classes; mitigated by warm-up and ramp.
- c2: assumption "target is a continuous Gaussian vector". Predict balanced Sinkhorn prototype codes (optimal transport). Risk: conflict with SIGReg, so SIGReg weight is small.
- c3: assumption "pixel shifts are the nuisance". Affine warp views, masked context predicts unmasked EMA target, orbit-averaged encode.

All three: vectorised views, time-based cosine schedule using ~80% of budget instead of the 1500-step cap.

Thrown away:
- Patch-token I-JEPA with MLP encoder: too slow and too many parts for 30 s CPU.
- Loss in wide projector space, 16-d bottleneck behind it: plausible but incremental.
- VICReg instead of SIGReg: a swap of regulariser, not fundamental.
- Only tuning lam, lr, batch: settings, not ideas.
- Mixing images as views: breaks digit semantics.
- Bigger encoder: fewer steps in budget, likely overfits 1,300 images.

Nothing was measured for accuracy; only the smoke test was run.
