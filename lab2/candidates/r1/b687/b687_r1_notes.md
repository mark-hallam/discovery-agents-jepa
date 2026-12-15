# b687 r1 notes

Assumption everyone takes for granted: the two views are symmetric corruptions of the same image, and an encoder trained only on masked inputs will behave well on the clean inputs it is probed on. If false, the probe sees out-of-distribution inputs and "invariance" is learned between the wrong things.

- c1: asymmetric. Heavily masked context predicts the embedding of the clean image. Probe inputs become in-distribution; harder masking forces part-to-whole inference.
- c2: target need not be the same image. After warm-up, views also predict a latent nearest neighbour's embedding, tightening class clusters for a 10-shot probe. Risk: early wrong neighbours merge classes (4 vs 9).
- c3: the returned function need not be the last iterate on one input. Multi-view centroid target, EMA weights, and shift-averaged encoding.

All three also vectorise masking, shift per sample, and use a time-based cosine schedule (the baseline's 1500-step cap likely wastes budget). That shared change is a confound for attribution.

Thrown away: patch-token I-JEPA with a transformer (too slow and fiddly for 15 minutes); shift-conditioned predictor (equivariance keeps nuisance in 16 dims); replacing SIGReg with VICReg (not clearly better); wider embedding plus learned linear bottleneck (little reason to expect a gain).

Nothing here was scored; only the smoke test was run.
