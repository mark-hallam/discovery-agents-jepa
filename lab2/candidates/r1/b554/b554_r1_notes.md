# b554 r1 notes

Assumption everyone takes for granted: the two things being matched are symmetric augmented views of the same image, embedded and regularised in the very 16-d space that is later probed. I split that into three sub-assumptions and broke one per candidate.

- c1: "target is the same image". False version: predict a neighbour image's embedding (neighbours from the encoder's own embeddings, refreshed, ramped in after 25% of time). Risk: early wrong neighbours get reinforced.
- c2: "views are symmetric". False version: targets are clean images (what encode() sees), contexts are 3 masked views at 25/37/50% drop; SIGReg on clean embeddings.
- c3: "prediction space = probe space". False version: 16-d bottleneck, predict and SIGReg in a 64-d projector space.

Shared plumbing in all three: vectorised per-sample masking/shifts, wall-clock cosine LR using 80% of the budget (baseline stops at 1500 steps).

Thrown away: EMA target encoder (SIGReg already prevents collapse, adds lag); pixel-space kNN positives (too close to a fitted data structure); convolutional encoder (slow on one thread, small payoff at 8x8); dropping SIGReg for VICReg (one setting change, not an idea); predicting masked-patch latents per position (needs a patch encoder, too much for 15 minutes).

Nothing was measured: smoke test only.
