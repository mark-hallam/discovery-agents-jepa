# m60 notes (Area E)

I looked for a non-Gaussian latent where population LeJEPA can be solved exactly over all encoders. A single bit works: every encoder of a bit is a two-atom law (bias m, half-gap h), population SIGReg has a closed form, and the whole problem reduces to a polynomial inequality r^8 - 8r + 7 >= 0 plus ln r <= r - 1. That gave R1: zero-bias optimal encoder, variance ceiling (6/7) ln 2, strictly positive residual SIGReg, and an exact global collapse threshold in lambda. Quadrature and brute-force search agree. Coq covers the one-variable optimisation on the zero-bias slice; the bias reduction and the Gaussian integrals are written proof only.

Dropped ideas:
- Symmetry group of population SIGReg among all maps is exactly O(d): true, short proof, but it is the usual isometry invariance of a radial-kernel MMD; likely folklore, and no time left to formalise it.
- Explicit non-identifiability counterexample for a uniform latent: known (the Gaussianising map is the argument behind Klindt et al.).
- "SIGReg is anti-ICA" for two bits read out in one dimension: false as stated; the preferred direction flips with scale and the threshold has no closed form.
- Universal local collapse slope for general encoders: outside my area, probably overlaps "Drive vs Decay".
- Lower bound on SIGReg for K-atom embeddings: my bound was vacuous for K >= 2.

Caveat: R1 is one bit and d = 1 only.
