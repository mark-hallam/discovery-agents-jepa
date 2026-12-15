# a27 r1 notes

Reformulation: JEPA with an MSE predictor plus a Gaussian/whitening regulariser is (approximately) a spectral embedding of the view graph (HaoChen-style spectral contrastive view), and in the linear case it is CCA between views. Two consequences drove the candidates:

- c1 (views, data-use): with 1-pixel shifts and patch drops the view graph barely links different images, so the top eigenfunctions are near-pixel features (PCA-like at best). Adding edges to 5 nearest pixel neighbours (used only to pick partners) makes class clusters the leading eigenfunctions.
- c2 (regulariser): SIGReg forces every 1-D marginal to be Gaussian, which fights the multi-modal cluster structure a 10-shot probe wants. Keep only mean/covariance constraints.
- c3 (architecture + encode): a linear skip path makes "shift/mask-robust PCA" reachable; averaging embeddings over 24 training-distribution views at encode time removes the train/test mismatch of the unmasked view.

All three also vectorise masking and shift per sample (faster, more steps).

Thrown away: EMA target encoder (adds little at this scale), pixel-space blur views (near reconstruction-like), cluster-assignment heads (Sinkhorn; too many knobs for 15 min), embedding-space NNCLR neighbours (noisy early, pixel kNN is already accurate on digits), bigger encoder (data-limited).
