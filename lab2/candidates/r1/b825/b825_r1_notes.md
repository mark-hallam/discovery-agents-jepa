# b825 r1 notes

Assumption everyone takes for granted: the two sides of the prediction are symmetric corrupted views of the same image, compared in the 16-d output space. If that is false, three things follow.

- c1: the target need not be corrupted. Masked, shifted contexts predict the clean image's embedding, which is also the only input encode() ever sees (the baseline never trains on it). SIGReg sits on the clean embeddings.
- c2: the target need not be the same image. After warmup, views also predict a nearest neighbour's latent, so clusters tighten for a 10-labels-per-class probe. Risk: early wrong neighbours merge classes (4 vs 9).
- c3: the loss need not live in 16-d. A 64-d projector carries the prediction and SIGReg; four views predict the others' centroid. Risk: bottleneck scale drifts, so a light 16-d SIGReg stays.

All three share a vectorised make_view (per-sample shifts, no Python loop over the batch) and a time-based cosine schedule, so more steps fit in 30 s.

Thrown away: EMA target encoder (SIGReg already prevents collapse), complementary-mask I-JEPA with positional predictor (half-image embeddings mismatch test input), conv encoder (too slow on one thread), lowering lam only (a setting, not an idea).

Not measured: no accuracy was run, per the rules.
