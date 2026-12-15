# b662 round 2 notes

Key fact from the harness: the probe standardises each dimension on the 100 labelled points, so per-dimension scale (e.g. Wiener gains) is irrelevant; what matters is that all 16 directions carry class signal and little nuisance. All three candidates keep the two best round-1 ingredients (clean-image target, second-moment regularizer instead of SIGReg) and change one fundamental thing each.

- c1 (views): the assumed nuisance group (1-px shift) is too small. Random affine warps (rotation, scale, shear) expose the real within-class variation of handwriting.
- c2 (architecture): guillotine/projector head. Loss lives in a 64-d expansion; encode() returns the 16-d bottleneck before it.
- c3 (objective, from optimal transport): Sinkhorn-balanced prototype codes as an extra latent target, pushing towards balanced clusters.

Thrown away: neighbour-prediction variants (all scored low in round 1); Wiener gain (undone by StandardScaler); info-theoretic logdet loss (0.829, unstable); linear CCA-style encoder (likely just reproduces PCA); encode-time group averaging (conv version scored 0.836, and it is architectural overlap with c1); DINO-style softmax without balancing (collapse risk in 30 s).

Smoke note: all files, like the baseline, overrun the 3 s smoke budget by about 2-3 s of one-time torch start-up; at 30 s they finish in about 26-29 s.
