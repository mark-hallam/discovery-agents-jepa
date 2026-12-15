# a78 round 2 notes

Observations from round 1: three gains look independent. Clean-image targets (0.844 to 0.852) fix the train/test input mismatch; a moment-only regulariser (0.860) stops SIGReg penalising cluster structure; superposition prediction (0.861) keeps the latent near-linear without forcing a linear encoder (hard linear skips all failed: 0.795, 0.536, 0.282). Since the probe standardises features, per-dimension scale tricks are irrelevant.

- c1: stack all three plus Polyak weight averaging. Highest expected score; tests additivity.
- c2: crossover (genetics) prediction: child built from patches of two parents, predict child latent from parent latents and the crossover map. Masking is crossover with a blank parent, so this generalises the view family toward compositional parts.
- c3: coarse-to-fine (multigrid) prediction: pooled or blurred contexts predict the clean latent, selecting for low-frequency shape.

Thrown away: population of encoders with fitness-based culling (no trustworthy unsupervised fitness), killing and reseeding weak latent dimensions (16 dims, noisy signal), latent-noise "channel coding" (Gaussian optimum, does not favour clusters), more neighbour-graph views (scored low twice), curriculum on mask ratio (a push-harder change, not a selection change).
