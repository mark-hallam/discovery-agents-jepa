# b252 r1 notes

Assumptions questioned: (a) training views and encode-time input may differ; (b) the latent must be an isotropic Gaussian; (c) the only valid "other view" is an augmentation of the same image.

- c1: clean-target JEPA. Masked/shifted students predict an EMA teacher's embedding of the clean, unshifted image, which is exactly what encode() sees. Heavier masking (6/16).
- c2: latent-neighbour prediction (label propagation / manifold learning). Views also predict a view of a kNN in the current learned latent; clusters classes for the 10-shot probe. Warm-up on plain views first.
- c3: coding-rate (rate-distortion log-det) regulariser replaces SIGReg; prediction in a 128-d expander; shift-averaged encode.

All three: vectorised per-sample shifts and masks, time-based cosine schedule instead of the 1500-step cap.

Thrown away: action-conditioned (shift-equivariant) predictor (keeps position info the probe does not want); conv encoder alone (just architecture tuning); VICReg (known, close to SIGReg); test-time averaging alone (not a method change); hyperparameter sweeps of lam (cannot measure accuracy anyway); pixel-space kNN targets (too close to a closed-form feature).

Not measured: no accuracy was run, per the rules. Only smoke tests.
