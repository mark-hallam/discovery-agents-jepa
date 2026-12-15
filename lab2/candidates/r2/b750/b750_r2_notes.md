# b750 round 2 notes

The probe standardises each dimension, so isotropy does not matter. What matters is how far apart classes are along each dimension compared with the spread inside each class. In round 1, the clean target and the neighbour target both helped, and the single-neighbour targets were noisy. So:

- c1: Rewrites neighbour prediction as Laplacian eigenmaps. The target is P@Z (lazy random walk over a kNN graph in latent space), and SIGReg plays the role of the orthogonality constraint. Averaging over neighbours lowers target noise.
- c2: Uses domain physics. Handwriting varies by slant, rotation, aspect and stroke width. A context view with those changes must predict the latent of the clean image.
- c3: Entropic balanced optimal transport (Sinkhorn) gives soft neighbour targets that are recomputed every step, with no hub images.

Engineering:
- Views are vectorised, and a latent memory bank speeds training about 2.5x over the baseline.
- Sinkhorn runs in float64 because float32 exp underflow made it slow.

Ideas I dropped:
- Returning fewer than 16 dimensions (outside the spirit of matched dimension).
- Test-time shift averaging (a mismatch with training).
- Using the predictor output as the embedding (Wiener readout already failed).
- A linear-skip encoder (weak).
- Coarse-to-fine renormalisation-group views (overlaps with c2).
- EMA weight averaging (incremental).
