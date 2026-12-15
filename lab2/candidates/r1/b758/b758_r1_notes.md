# b758 r1 notes

Diagnosis of the baseline (from reading only, nothing measured): training views always have 4 patches masked, but the probe sees unmasked images (out of distribution); the 1500-step cap and per-sample Python mask loop waste the budget; symmetric invariance on mild views gives little pressure to encode digit identity.

- c1: asymmetric masked-context -> clean-target latent prediction, variable heavy masking. Fixes the train/test input mismatch.
- c2: conv encoder, losses in a 64-d projector space, 16-d pre-projector bottleneck returned. Weak SIGReg on the bottleneck for scale only.
- c3: neighbour latent prediction (mean of k=4 batch neighbours' other-view embeddings), ramped in after warm-up, to tighten clusters for the 10-shot probe.

All three share vectorised views and a time-based warmup+cosine schedule (a confound; c3 is closest to baseline otherwise).

Discarded: EMA target encoder (SIGReg already prevents collapse, slow targets waste a 30 s budget); output whitening/BatchNorm on embeddings (too close to rule 2); per-patch token I-JEPA with a transformer (too slow on one CPU thread); raising SIGReg weight alone (just a setting).

Untested risks: c3 neighbours may be wrong early and reinforce errors; c2 bottleneck may be poorly conditioned for the probe; conv steps are slower.
