# b456 round 2 notes

Round 1 lesson: the clean, unshifted, unmasked target (what encode() sees) was the biggest win (0.843-0.859). All three r2 candidates keep it and start from the best r1 settings (lr 2e-3, cosine LR, random 3-8 dropped patches, SIGReg on clean + context embeddings, 1 thread). The timer now starts at the top of train() so one-off torch import/optimizer setup counts against the budget.

- c1: adds my r1 neighbour idea (0.829, +0.03 over baseline) on top: a lightly masked view of a kNN neighbour must also predict the clean target of the anchor. Bets that the two gains stack.
- c2: merges the two best r1 lines: EMA teacher supplies the clean target and the hidden-patch target (I-JEPA part-to-part), mask-conditioned predictor, SIGReg instead of VICReg.
- c3: lower-variance target (centroid of 3 clean shifts) and encode() averages the 9 clean shifts, matching train and probe.

Discarded: conv encoders (both r1 conv tries scored low), expansion projector (0.670), transformation-conditioned predictor (0.653), wider/deeper MLP (fewer steps in 24 s), larger embedding (rule 5).
