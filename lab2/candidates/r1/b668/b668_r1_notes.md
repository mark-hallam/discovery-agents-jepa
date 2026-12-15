# b668 r1 notes

Assumption taken for granted: the two views are symmetric corruptions and the embedding should be invariant to them. If false, the encoder is trained off-distribution (never sees a clean image, yet is probed on clean images) and discards information that PCA keeps.

- c1: clean unmasked image as the prediction target; context views masked and shifted. Fixes the train/probe input mismatch.
- c2: disjoint complementary masks with a mask-conditioned predictor, so prediction cannot be solved through shared pixels; also predicts the whole-image latent.
- c3: shift-conditioned (equivariant) predictor with larger shifts, so the encoder need not be shift-invariant. Masking left as in the baseline to isolate the idea.

All three vectorise the per-sample mask loop, drop the 1500-step cap and cosine-decay LR over 85% of the budget, so they take more steps than the baseline. This is a shared confound when comparing against the baseline.

Thrown away: EMA target encoder (SIGReg already prevents collapse, adds cost); conv encoder (would confound the objective ideas); test-time shift averaging in encode (re-imposes invariance); standardising outputs with statistics from X (too close to the banned fitted whitening); VICReg instead of SIGReg (a setting change, not a new idea).

Nothing was scored; only the smoke test was run.
