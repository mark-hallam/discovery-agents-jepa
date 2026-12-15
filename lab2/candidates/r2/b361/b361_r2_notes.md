# b361 round 2 notes

Assumption named: "what the probe needs is whatever a deep, view-invariant 16-d code learns". PCA-16 beats every JEPA so far with a purely linear, low-variance map, which suggests our losses come from variance (shift and SGD noise) and from throwing away linear global structure, not from a weak objective.

All three build on my best round-1 candidate (disjoint-part prediction, 0.850):
- c1: lower embedding variance at no training cost. Centre-weighted average of the encoder over the 9 one-pixel shifts at encode time, plus Polyak-averaged encoder weights.
- c2: the encoder is a learned linear map plus a gated nonlinear MLP residual, so the PCA-like linear structure is easy to keep. Everything is trained by the JEPA loss; nothing is fitted in closed form.
- c3: combines my two round-1 ideas. The context code predicts the wide 256-d EMA-target hidden latents of the complementary patches and of the full image.

Also fixed the timing: the clock now starts at train() entry. Setup took about 1.9 s under load and was not being counted.

Discarded:
- Nearest-neighbour targets (scored 0.82 in round 1).
- Expander heads (0.74).
- Second-moment-only regularisers (0.63).
- Input whitening or mean-subtraction, which might count as fitting on X.
- Ensembles of small models, which cannot be aligned within 16 dimensions.
