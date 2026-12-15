# b343 r1 notes

Baseline weaknesses I targeted: (a) the encoder never sees an unmasked image in training but is probed on unmasked ones; (b) two-view invariance only rewards what survives masking, not completeness; (c) nothing pulls same-class images together, which matters with 10 labels per class; (d) hard 1500-step cap, one shift per batch, slow per-sample mask loop.

- c1: masked contexts predict the embedding of the clean image (train/test input match), three contexts per target, heavier masking.
- c2: conv encoder; 16-d embedding of a masked view must predict an EMA target encoder's 4x4 local feature tokens of the clean image (dense latent prediction through the bottleneck).
- c3: extra prediction target is a view of a nearest neighbour in the learned embedding space (cross-image positives), ramped in after warm-up.

All three: vectorised per-sample views, time-based cosine LR, no step cap.

Discarded: pixel-space kNN positives (too close to a closed-form data fit, rule 2); VICReg/Barlow regulariser swap (not obviously better than SIGReg at 16-d); wider/deeper MLP only.

Nothing was measured: only the 3-second smoke test was run, so all expected gains are untested hypotheses. c3's neighbours may be wrong-class early; c2 is the highest-variance candidate.
