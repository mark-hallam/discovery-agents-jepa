# b377 r1 notes

Diagnosis: the baseline trains only on masked views but is probed on clean images, caps itself at 1500 steps with a slow per-sample mask loop, shares one shift across the batch, and forces full view-invariance directly on the 16-d output.

- c1: masked contexts predict the latent of an unmasked view (target distribution = probe distribution), heavier context masking, SIGReg on clean embeddings only.
- c2: conv encoder; prediction and SIGReg moved to a 64-d projector so invariance pressure does not strip the 16-d bottleneck; shift-averaged encode.
- c3: latent nearest-neighbour targets after warm-up, to cluster same-digit images for the few-label probe. Neighbours come from the learned encoder, not pixel space.

All three share vectorised per-sample views and a time-keyed warmup/cosine LR (more steps in 30 s).

Discarded: EMA target encoder (SIGReg already prevents collapse, and it halves useful steps); VICReg/Barlow in place of SIGReg (a regulariser swap, less likely to matter than views); pixel-space kNN positives (too close to a fitted non-learned structure); patch-token I-JEPA with a transformer (too slow on one CPU thread for 30 s); wider random-feature heads (rule 2).

Nothing was scored: only the smoke test was run.
