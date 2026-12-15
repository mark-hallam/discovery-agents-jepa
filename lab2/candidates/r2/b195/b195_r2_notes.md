# b195 round 2 notes

Base: the best r1 recipe (second-moment regulariser, disjoint half views, clean-image target, time-based cosine LR). Each candidate changes one structural assumption.

- c1: the probed space need not be the loss space. A 16-d BN bottleneck feeds a 64-d projector; whitening and prediction act on the projector, so the 16-d code is not forced isotropic (whitening inflates noise axes, which is what hurts a 10-shot probe against PCA).
- c2: invariance discards content; PCA keeps it. A target-conditioned predictor (query = keep map of the target region) must predict halves, quarters and the whole image from one code, so the code must keep where-is-what.
- c3: CCA view of JEPA. Diagonal-gain predictor plus exact second moments makes a linear path do SGD-CCA (a PCA-like floor); a zero-init MLP residual adds non-linearity; encode applies the Wiener gains.

Discarded: orbit pooling again (r1 c1 scored 0.60, too slow); neighbour targets (all about 0.82-0.83); an InfoNCE swap (not latent prediction in spirit); a Fourier/phase-invariant input (hand-crafted features, rule-risky).

Timing: the smoke test reports about 6 s for a 3 s budget, and so does the unchanged baseline. That is a one-time torch warm-up; a warm re-run of train() keeps to its budget.
