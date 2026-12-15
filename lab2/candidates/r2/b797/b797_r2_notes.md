# b797 round 2 notes

Assumption taken for granted: the encoder only needs to be invariant to the corruptions we apply (patch masking, 1-pixel shift) of the same image, using an MLP. Round 1 showed the single biggest win was dropping "both views corrupted" (clean target, about 0.84). Every candidate here keeps the clean target and changes one other assumption.

- c1: what if the target need not come from the same image? Clean-target JEPA plus a top-3 nearest-neighbour clean target after warm-up (merges the two best round-1 lines, 0.841 and 0.836).
- c2: what if an MLP is the wrong encoder? A small conv encoder (3x3 weight sharing, im2col) matches the local, translational nuisances. Fewer steps fit (about 3x slower per sample), so batch 128 and lr 2e-3.
- c3: what if masking and shifts are the wrong nuisances? Contexts get affine warps, stroke thickness jitter and contrast, plus lighter masking.

Thrown away: replacing SIGReg with second-moment terms and projector heads (all scored low in round 1); EMA target encoder (LeJEPA does not need it, costs steps); test-time shift averaging in encode() (encoder never sees clean shifted images with a full mask, so off-distribution); complementary-mask views (0.718).
