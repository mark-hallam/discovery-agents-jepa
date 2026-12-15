# a44 r1 notes

Observations on the baseline: make_view loops over the batch in Python (slow), the step cap of 1500 wastes budget, one shift is shared by the whole batch, and training always drops exactly 4 patches while encode() sees a clean, fully unmasked input, which is a train/test mismatch. All three candidates vectorise views (per-sample shifts and masks), drop the step cap, and use warmup + cosine LR over 85% of the budget.

- c1 (views/data-use): 4 views per image, all-pairs prediction, mask count 0-6 so clean inputs are in-distribution.
- c2 (objective): I-JEPA-style. Masked context (6-10 patches dropped) plus its keep-mask go into the predictor, which predicts the clean image's embedding, the same embedding the probe sees.
- c3 (architecture): small conv encoder on (image, mask) channels for a locality and translation bias.

Considered and dropped: an EMA target encoder (SIGReg already stops collapse, and it adds tuning), VICReg covariance on top of SIGReg (mostly redundant), averaging embeddings over test-time views (stochastic encode, and it adds little), and raising the SIGReg weight (just a setting, not an idea).

Timing: the first train() call in a fresh process carries about 3 s of torch warm-up (the baseline has it too). With a 30 s budget, the loop stops at 25.5 s, so the total stays under budget.
