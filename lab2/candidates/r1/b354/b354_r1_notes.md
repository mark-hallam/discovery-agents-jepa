# b354 r1 notes

Assumptions I questioned: (1) the target must be another augmentation of the same image; (2) the target must come from a noisy augmented view; (3) the latent should be an isotropic Gaussian.

- c1: predictor also predicts the latent of a shift-tolerant pixel nearest neighbour (tangent-distance idea from classic digit recognition). Neighbours only choose targets, never form the embedding. Flag: check against rule 2.
- c2: EMA teacher on the clean image, averaged over the 9-shift orbit (Reynolds operator, invariant theory); student sees 6/16 patches dropped; encode uses the same orbit average, so train and test inputs match.
- c3: SIGReg swapped for a coding-rate log-det term (rate-distortion / MCR2) with only mean variance pinned, allowing multimodal, non-uniform spectra.

All three: vectorised per-sample shifts and masks, no 1500-step cap, time-based cosine LR over 85% of the budget.

Thrown away: conv encoder (little to gain at 8x8); DINO-style prototypes (not latent prediction); latent-space kNN targets (noisy bootstrap, weaker than pixel neighbours); VICReg (too close to c3); hard batch whitening (unstable in 16-d); multi-block I-JEPA with patch tokens (too slow for 30 s CPU); test-time shift averaging alone (folded into c2).

Smoke tests only.
