# b545 round 2 notes

All three build on the strongest round-1 recipe (b180_c1, 0.844): masked+shifted context views predict an EMA teacher's embedding of the clean image, SIGReg on student embeddings, time-driven cosine LR. Each adds one distinct idea aimed at the gap to PCA-16 (class separation under few labels):

- c1: marginalise translation. Target = teacher averaged over all 9 one-pixel shifts; encode() averages over the same 9 shifts. Removes translation noise from the probed dims.
- c2: richer, digit-specific nuisances (affine, stroke thickness, contrast) in context views, so invariance is learned to the things that vary between writers rather than only 1-px shifts and holes.
- c3: cross-image targets from shift-tolerant pixel kNN over the full set. Round-1 neighbour ideas (0.82) mined neighbours in-batch from an immature latent; pixel kNN on digits is very reliable and available from step 0. kNN only chooses pairs, it is never the embedding.

Timing: t0 now starts at train() entry (under host load, model setup alone took ~3 s; round-1 files overshot the 3 s smoke budget).

Discarded: wider projector/predict in 64-d (my r1_c2 lost), conv encoder (slow, 0.73), pure lambda/LR tuning (a setting, not an idea), complementary-mask part prediction (0.831, no clear path past PCA).
