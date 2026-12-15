# b572 round 2 notes

Assumption everyone keeps: the encoder is a flat pixel MLP called once on the raw image, and the predictor gives one point estimate. All three candidates start from the best round-1 objective (b361_c3, 0.850: disjoint complementary patches plus clean-image target, shift-conditioned predictor) and each breaks a different one of these.

- c1 (architecture): small 2-layer CNN over (masked image, mask) channels. About 8x slower per step than the MLP, so the batch drops to 192, but local weight sharing should suit 10-shot probing better.
- c2 (target/encode): encode() is the mean of the encoder over the 9 one-pixel shifts. The same pooled clean embedding is the JEPA target and the SIGReg anchor, so the training target and the test-time code are the same function.
- c3 (predictor): winner-takes-all predictor with 4 hypotheses. Half-masked digits are ambiguous, so MSE drags ambiguous classes toward their mean.

Considered and dropped:
- Second-moment regulariser (b499_c2 scored 0.628).
- 64-d expander heads (scored about 0.74).
- Nearest-neighbour targets (scored about 0.82).
- Per-sample L2 normalisation in encode (StandardScaler in the probe makes it near-irrelevant).
- Wider target latent (b361_c1, 0.838, no better than the plain clean target).

Smoke test note: the baseline itself returns in about 5.8s on a 3s budget, which is a fixed startup cost. At 30s all candidates stop training at 0.82x the budget.
