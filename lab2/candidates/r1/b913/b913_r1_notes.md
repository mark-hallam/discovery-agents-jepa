# b913 r1 notes

Diagnosis: the baseline encoder never sees an unmasked image in training yet is probed on unmasked ones; its Python masking loop and 1500-step cap waste the budget; and invariance-only prediction lets the code drop stroke content that PCA keeps.

Kept:
- c1: masked views predict the clean-image embedding (test-time input is in training). Vectorised views, time-based cosine LR.
- c2: assumption questioned: "views must come from the same image". Target is a mutual latent nearest neighbour after warm-up (graph label-propagation idea from semi-supervised learning).
- c3: assumption questioned: "JEPA means invariance". Mask-conditioned predictor predicts the embedding of a disjoint complementary part, forcing content into the code.

Thrown away: wider/deeper encoder (not fundamental); EMA target network (SIGReg already prevents collapse, EMA slows a 30 s run); replacing SIGReg with VICReg terms (a setting swap); rate-reduction/cluster prior on latents (risky without labels, could fragment classes); conv encoder (too slow on one thread for uncertain gain); tuning lambda only.

Risks: c2 neighbours may cross classes (4 vs 9); c3 parts of 8x8 digits may be too small to embed stably. Nothing was scored; only smoke tests run.
