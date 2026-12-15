# a80 r1 notes

Checklist pass over the baseline, most common failure first.

1. Wasted budget (c1). The first AdamW step lazily imports torch._dynamo, about 2-3 s of the 30 s budget on this box; the baseline also stops at 1500 steps (about 20 s) and uses a constant LR. c1 pre-imports at module load, trains to wall-clock with warmup+cosine LR, and gives each image its own shift (the baseline shifts the whole batch identically). Views are vectorised; same masking distribution.
2. Noisy single-view target (c2). Standard LeJEPA multi-view: 4 views per image, predict the mean embedding of the other views, SIGReg over all views. Pred loss scaled x2 to keep the baseline's loss balance.
3. Moving target (c3). Standard I-JEPA/BYOL EMA target encoder (0.99 to 1, cosine), stop-grad targets, SIGReg on online, encode with EMA weights.

All three keep the predictor, 16-d output and MLP encoder. Full 30 s runs returned in 18-26 s with finite outputs.

Discarded: input standardisation fitted on X (rule 2 risk); bigger encoder (unproven, slower steps); raising SIGReg weight or rescaling embeddings for the probe (cannot check without a probe); pixel targets (rule 1).
