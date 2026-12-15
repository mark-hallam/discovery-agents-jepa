# Notes (m03, area F)

Method: listed about nine candidates, then asked which assumption everyone makes. The assumption: "latent prediction makes the encoder drop what is unpredictable". I asked when it is false. It is false when one encoder serves both branches and the lagged covariance K is not symmetric: an innovation is noise as a target but signal as context one step later. The borrowed tool is from matrix analysis and physics: the numerical radius of the shift operator, i.e. the standing-wave (particle in a box) eigenvectors of the path graph, which gives the exact optimum sin^2(pi/(n+1)) and the half-sine encoder.

Chosen result: R1, exact optimum of 1-d shared-encoder whitened linear JEPA for general K (depends only on the symmetric part), closed forms on the n-tap delay line, exact price of erasing the noise coordinate, zero loss with two encoders. Coq proves the core inequality and attainment for all n.

Dropped:
- Noise as implicit ridge vs stop-gradient invisibility: true but near-trivial.
- One-mode vs two-mode WTA gap for Gaussian futures: Lloyd-Max, known.
- WTA two-mode predictor fits any two-valued embedding: trivial.
- SIGReg penalty of a coin-flip direction: weak.
- Symmetric-K collapse theorem: known CCA.
- General d on the delay line: no closed form found (numerics only).
- Nonlinear predictor on coin delay line: could not make exact.
- Rotation blindness: folded into part (B).

Caveat: ingredients are classical; novelty is the JEPA statement and counterexample. Only one result submitted.
