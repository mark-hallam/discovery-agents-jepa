# b341 r1 notes

Assumption taken for granted: the two views are symmetric corruptions of the same image and the embedding should be invariant to them. If false, three things follow.

- c1: the probe sees clean images, yet training never does. Make the clean image the target, predicted from heavily masked contexts, and regularise the clean embeddings.
- c2: "same image" is not the only source of a positive. Predict the embedding of a nearest neighbour image (bank refreshed every 25 steps, after a warm-up), which pulls classes together for the 10-shot probe. Risk: early neighbours are wrong and get reinforced.
- c3: invariance throws away detail PCA keeps. Tell the predictor the relative shift and target mask so the code can stay equivariant, and add a linear skip path in the encoder.

All three also use per-sample shifts (baseline shares one shift per batch), vectorised masks, cosine LR, and no 1500-step cap.

Thrown away: an EMA target encoder (LeJEPA does not need it, costs time); a wider projector head for SIGReg (probe dims stay 16, unclear gain); pixel-space kNN positives (close to a fitted data trick); clustering losses (drifts from JEPA).

Nothing was scored; only the smoke test was run.
