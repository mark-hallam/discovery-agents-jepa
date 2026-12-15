# b336 r1 notes

Thought experiment: the ideal embedding is invariant to shift, occlusion and writing style, and distinguishes digit identity. Three assumptions in the baseline contradict that, one candidate each.

- c1: training only ever embeds masked images, but encode() only sees clean ones. Fix: the target is the clean-image embedding; three heavily masked contexts (5-10 of 16 patches hidden) predict it; SIGReg on clean embeddings only.
- c2: "two views = same image" can only teach shift/mask invariance. Fix: after warm-up, predict the embedding of a latent nearest neighbour (graph rebuilt from the encoder itself), giving style invariance.
- c3: "embeddings should be Gaussian" forbids multimodal clusters. Fix: second-moment-only regulariser plus Sinkhorn (optimal transport) balanced prototype codes as an extra latent prediction target.

All three: per-sample shifts, vectorised masking, time-based loop (no 1500-step cap), cosine LR decay.

Thrown away: Lie-generator equivariant predictor (keeps position information the probe does not need); EMA target encoder (patch, not a principle); bigger encoder; hyperspherical uniformity (close to SIGReg); pixel-kNN positives (too near a closed-form fit).

Untested for accuracy by rule; only smoke-tested. Smoke timing overshoot is fixed start-up cost, also seen in the baseline.
