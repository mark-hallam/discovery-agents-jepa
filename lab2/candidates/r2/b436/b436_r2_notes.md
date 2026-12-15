# b436 round 2 notes

Round 1 lesson: clean targets and mean-shift (kNN-averaged EMA targets, b559_c2, 0.840) helped; replacing SIGReg with coding rate hurt badly. PCA wins by keeping linear pixel geometry and all information, so I attacked two assumptions: that the encoder must be deep and nonlinear, and that embeddings must be invariant to augmentations.

- c1: linear skip path plus gated MLP residual (semiparametric model), on the b559_c2 mean-shift objective. The linear path can reach a PCA-like map; the MLP adds cluster structure.
- c2: action-conditioned predictor (robotics forward model). The predictor gets the context's shift and mask and the target's shift, and predicts the EMA embedding of the clean shifted target. The encoder can stay equivariant and keep position detail.
- c3: Rao-Blackwellised targets. The target is the EMA embedding averaged over all 9 shifts, mean-shifted to its kNN; encode() uses the same 9-shift average.

Thrown away: a larger EMB space with a projector (scored 0.816 in round 1); coding-rate regularisers (0.687); a closed-form ridge predictor (0.813); test-time kNN smoothing of embeddings (fits on the test set, borderline under rule 2); cosine-similarity loss (only a tweak); a wider encoder (time-limited at 30 s on one CPU).
