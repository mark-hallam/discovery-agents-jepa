# b364 round 2 notes

Key anomaly found in the harness: the probe fits a StandardScaler on the 10-shot support set, so any per-dimension rescaling of the embedding (e.g. Wiener gains) is undone. Only the subspace and the shape of the class clusters matter, so ideas must change those.

c1 (views): the baseline teaches invariance only to 1-px shifts and dropout. Same-class digits differ by slant, rotation, size and stroke width, so each view gets a random small affine warp plus thickening/thinning. Built on the best archive recipe (second-moment regulariser, clean view tied in).

c2 (architecture): PCA (linear) beats every JEPA, which hints the 100k-param MLP overfits 1,300 images. Linear path on the rescaled masked image plus a gated, more strongly decayed nonlinear residual.

c3 (combination): my conv encoder with 9-shift group averaging (0.836) plus the moment regulariser (0.850) and clean view: two orthogonal symmetry fixes.

Thrown away: Wiener/gain output scaling (nullified by StandardScaler); more neighbour-prediction variants (all ~0.82-0.83); a purely linear JEPA (cannot exceed what a linear map offers, so at best matches PCA); ensembles split across 16 dims (too few dims each); larger predictors (no sign the predictor is the bottleneck).
