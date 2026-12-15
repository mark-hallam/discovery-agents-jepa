# b215 r1 notes

Diagnosis: the baseline learns only what is invariant to shift+mask, probes a view distribution (clean images) it never trained on as a target, and stops at 1500 steps. PCA wins by keeping broad pixel content.

- c1: masked views predict the clean image's latent, so the probed embedding is the target itself. Variable mask ratio.
- c2: I-JEPA-style. The global embedding plus a position code must predict latents of nine 4x4 patches (jointly learned patch encoder, SIGReg against collapse). Forces content retention, in latent space. My best guess.
- c3: also predict the stop-grad latent of the nearest other image in the batch, ramped in after warm-up, to tighten clusters for the 10-shot probe.

All three: vectorised views, time-based warm-up plus cosine LR, no step cap.

Thrown away: EMA target encoder (SIGReg already prevents collapse); wide projector head with loss off the 16-d output (probed layer then unregularised); VICReg swap; conv encoder; fitting whitening at encode (breaks rule 2).

Untested for accuracy by design; smoke-tested only. Budget use is 85% of the argument; a fixed 2 to 3 s first-call overhead appeared under machine load (baseline shows it too).
