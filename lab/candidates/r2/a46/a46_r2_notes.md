# a46 round 2 notes

Round 1 gains were small and came from separate, independent fixes (full budget + cosine LR, per-image shifts, EMA encoder, clean view, shift-averaged encode). My own EMA-target and redundant-regulariser ideas did not beat those.

- c1: stack the independently helpful pieces with safety guards (grad clip, NaN stop, step-time margin, 0.8 budget). Highest expected score, lowest risk.
- c2: richer augmentation. Digits vary by small rotation, scale and shear, not just 1-px shifts; invariance to those is the classic way to beat PCA on digits. Per-image affine warps via grid_sample, milder warp on the target view.
- c3: I-JEPA-style predictor conditioned on the target view's shift and keep mask, so the encoder need not discard detail the predictor cannot locate. Residual predictor defaults to identity.

All three finished in about 24 s at a 30 s budget in a local timing check, with no collapsed dimensions. No accuracy was measured.

Thrown away:
- Anisotropic SIGReg target (an ordered variance spectrum): the probe StandardScales features, so scale priors are removed.
- More views per image: round 1 multi-view results were the worst.
- Mask-averaged encode: scored 0.25 in round 1.
- A learned linear-skip encoder: my round 1 version scored 0.792.
