# b354 round 2 notes

Round 1 pattern: the two winning lineages were (a) masked contexts predicting the CLEAN image embedding (0.83) and (b) cross-image neighbour targets (0.82-0.83). Projector/expander tricks and replacing SIGReg (my log-det, 0.755) all hurt, so I dropped those directions.

- c1: merge (a) and (b): one context predicts the clean self embedding, the other the clean embedding of a shift-tolerant pixel neighbour (ramped to p=0.4). Best single bet.
- c2: assumption broken: "masking = scattered random patches". Contexts keep one contiguous rectangle (I-JEPA style), so prediction is whole-from-fragment, not inpainting. Three contexts share one clean target.
- c3: tool from invariant theory: the encoder output is the Reynolds average over the 9-shift orbit (used as target and at encode time), so the probe sees exactly shift-invariant features. Unlike my r1 orbit idea, the averaging is part of the encoder at inference, with no EMA teacher.

Thrown away: probe-scale tricks (probe standardises features, so pointless); learned anisotropic Gaussian prior (log-det lineage failed); conv encoder (b830 conv got 0.794, slow on 1 CPU thread); linear predictor; mean-shift targets (0.813, weaker than plain neighbours); fixed Sobel/HOG input stem (borderline under rule 2).
