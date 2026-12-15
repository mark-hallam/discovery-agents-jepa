# a52 r1 notes

The assumption everyone accepts here is that SIGReg's target should be isotropic N(0, I). That whitens the embedding. An L2-regularised 10-shot logistic probe puts the same prior on every dimension, so whitening gives noise dimensions as much weight as signal dimensions. PCA-16 keeps its decaying spectrum, which acts as a better prior.

The law: with target z_k ~ N(0, s_k^2), the MSE prediction loss weights dimension k by s_k^2. The encoder then puts the most view-invariant factors in the high-variance slots, which is a learned PCA-like ordering. I set s_k^2 = 1/k, matching the roughly k^-0.85 decay of the digit spectrum (c1).

The second symptom is a train/test mismatch: encode() feeds an all-ones mask that training never sees. c2 makes the clean image the prediction target.

c3 brings in a tool from spectral graph theory. Using kNN neighbours as the second view gives a Laplacian-eigenmaps-like objective.

All three now count optimiser setup (about 1.2s) in the budget and stop based on measured step time.

Ideas I threw out:
- test-time view averaging (a patch, not a law)
- a learnable per-dimension scale (it collapses back to isotropic)
- post-hoc rescaling by cross-view correlation (too close to fitted whitening)
- a linear encoder (gives up nonlinearity)
- an EMA target encoder (no evidence it is the bottleneck)
