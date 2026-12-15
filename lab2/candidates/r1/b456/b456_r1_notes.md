# b456 r1 notes

Diagnosis of baseline: (a) encode() sees clean unshifted images but training only ever sees masked, shifted ones; (b) 1500-step cap and a per-sample Python masking loop leave most of the 30 s unused; (c) a flat MLP must learn translation from 1,300 images; (d) invariance to mask/shift alone gives little reason for same-digit images to cluster, which is what a 10-shot probe needs.

- c1: masked views predict the clean image's embedding (same encoder, no stop-grad, SIGReg on clean embedding); variable mask ratio; full budget with cosine LR.
- c2: small conv encoder on image+mask channels, per-sample affine views.
- c3: predictor also predicts a nearest neighbour's embedding; neighbours bootstrapped from pixel kNN, then re-mined in latent space. kNN only selects pairs, never used as features; flagging in case the judge reads rule 2 more strictly.

All share vectorised views and a time-based cosine schedule.

Discarded: EMA target encoder (SIGReg already prevents collapse; short run); per-patch I-JEPA targets; test-time view averaging; larger hidden embedding truncated to 16 (close to a projection trick).

Untested: no accuracy was measured, per the rules. Only smoke tests and short timing runs on random data.
