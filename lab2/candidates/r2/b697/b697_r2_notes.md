# b697 round 2 notes

Base: b211_c3 (Sinkhorn prototype-code prediction, 0.878) is the only PCA-beater, so all three build on its objective but change a different fundamental thing.

- c1 (target-encoder): the assumption is that targets should come from another corrupted view. My r1_c2 (0.842) showed a clean EMA teacher helps; here the teacher's clean-image Sinkhorn code becomes the target, matching what encode() sees. Teacher is returned.
- c2 (data-use): label propagation on codes. Sinkhorn scores are smoothed over 5 latent kNN from a clean-latent memory (refreshed every 25 steps), after a warm-up. Point-level neighbour targets in r1 (0.82-0.84) were weak; code-level smoothing should be gentler.
- c3 (architecture): conv encoder plus 9-shift averaged encode (my r1_c3, 0.826) moved onto the stronger objective.

Thrown away: multi-granularity prototype heads (likely a small tweak), outputting the soft assignment itself as the embedding (loses within-cluster geometry the probe needs), complementary half-plane targets (r1 0.766), coding-rate regulariser (r1 0.76-0.82), a larger prototype count sweep (just a setting).

Risks: c3 has fewer steps per second; c1 EMA schedule untuned.
