# b751 r1 notes

Thought experiment: the ideal embedding is invariant to shift/mask, distinguishes digit identity, and is clustered so 10 labels per class suffice. Three contradictions found in the baseline, one candidate each.

- c1: the probe sees clean images, but training never does and targets are themselves corrupted. Target = clean-image latent; contexts masked harder (6/16).
- c2: "positives come from the same image" is an assumption. After warm-up, predict the latent of a nearest neighbour in the encoder's own embedding space (graph refreshed every 25 steps, half self pairs).
- c3: SIGReg demands unimodal Gaussian projections, clusters are multimodal. Swap for a two-moment Gaussian KL (trace minus log-det), a rate-distortion tool.

Shared plumbing: vectorised per-sample views, no 1500-step cap, time-based cosine LR, stop at 0.82 of budget.

Thrown away: Sinkhorn prototype codes (may not count as latent prediction); shift-conditioned predictor (makes embedding less invariant, hurts probe); EMA target encoder (redundant with SIGReg, slow to pay off in 30 s); conv encoder (a patch, not a principle); identity predictor (degenerate JEPA); wider nets (no principle).

No accuracy measured, per rules; smoke tests only.
