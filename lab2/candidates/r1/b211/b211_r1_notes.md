# b211 r1 notes

Assumptions I questioned, one per candidate:
- c1: "both views come from the same image". Targets are EMA latents of the clean image or of a latent-space nearest neighbour (graph random walk, as in diffusion maps), refreshed during training. SIGReg also applied to clean images, since that is what the probe sees (without it clean embeddings shrank).
- c2: "embeddings should be isotropic Gaussian". SIGReg punishes clusters; swapped for a coding-rate log-det term (rate-distortion theory) on sphere-normalised latents.
- c3: "the target is a continuous point". Sinkhorn optimal-transport prototype codes, swapped prediction through the predictor, plus latent regression. Needed BatchNorm centring and a light SIGReg; it collapsed to a point, then to 3 dimensions, without them.

Shared plumbing: vectorised per-sample shifts and masks, no 1500-step cap, time-based cosine LR, wider encoder.

Thrown away: shift-conditioned (world-model) predictor, keeps information but does not help a 10-shot probe; test-time shift averaging, ensembling not a new idea; pixel-space kNN positives, too close to a closed-form fit; multi-block I-JEPA masking, too small a change.

Unverified: no accuracy measured. Checked only smoke test, timing, and embedding spectrum at 8-12 s. c1 still has low effective rank (about 7), the main risk.
