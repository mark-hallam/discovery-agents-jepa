# b223 round 2 notes

Law used: at a stationary point of [prediction error - mu * coding rate], each latent direction gets variance
var_i = mu / (2 (1 - rho_i^2)) - eps^2, where rho_i is how predictable that direction is from the other view.
So the embedding is decided by what the target makes predictable, not by the encoder. Each candidate changes
what is predictable. All keep mu=1, eps^2=0.25 and loss weights summing to 1, so the floor stays 0.25.

- c1: targets are latent neighbours and the clean image, so only class-level features keep high rho.
  Combines my r1 coding rate (0.877) with b596's kin targets (0.861), whose SIGReg fought the clusters.
- c2: predictor is told the relative shift and target mask (action-conditioned), so pose stops being noise
  and the encoder need not be invariant.
- c3: blended images must predict blended clean latents (superposition), pinning the MLP to be linear
  between samples.

Thrown away: centroid targets and 72-view test averaging (both failed in r1); EMA weights (cosine decay
already does it); MCR2 with learned clusters (too close to k-means features, rule 2 risk); transductive
encode using test neighbours (against the spirit of the probe); linear+residual encoder with coding rate
(just a merge, less new than c3).

Not measured: no accuracy was run, only the 3-second smoke test.
