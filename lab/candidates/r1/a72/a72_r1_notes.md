# a72 r1 notes

Reasoning: the baseline has three cheap weaknesses. (1) Train/test mismatch: every training view has 4 patches dropped, but encode() feeds a clean image with mask=all-ones, an input the encoder never saw. (2) Throughput: per-sample Python mask loop plus a 1500-step cap waste the 30 s budget; all three candidates use a vectorised make_view with per-sample shifts and a time-only stop (0.85 of budget). (3) Inductive bias: PCA wins in a 10-shot linear-probe regime because it is linear and smooth.

c1 targets (1): predict the clean image's latent from a masked/shifted context (asymmetric I-JEPA-like).
c2 targets (3): linear-dominant encoder with a zero-gated MLP residual.
c3 changes the objective: LeJEPA-style prediction of the mean latent of the other 3 views.

Discarded: rescaling embeddings to an anisotropic spectrum at encode time (the effect depends on whether the probe standardises features, unknown); EMA target encoder (SIGReg already prevents collapse, extra cost); patch-level latent prediction (too slow to build and tune in 15 min); lowering SIGReg weight (a setting, not an idea).

Note: a fresh process spends about 3 s of one-time torch warm-up inside the first step; with a 30 s budget the total stays near 28 s.
