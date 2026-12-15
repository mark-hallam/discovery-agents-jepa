# b697 r1 notes

Taken-for-granted assumptions I questioned:
- "A positive pair is two views of one image." c1 breaks it: half the targets are a view of a neighbouring image (shift-tolerant pixel kNN candidates, re-ranked by the learned embedding). Tool from manifold learning.
- "Both views are corrupted, and encode() sees data it never trained on." c2 breaks it: an EMA target encodes the clean image, the online net predicts it from light and heavy masks; the EMA net is returned.
- "The embedding is one forward pass." c3 treats it as an estimator and averages over the 9 shifts (Rao-Blackwell idea from statistics), with a conv encoder.

Shared plumbing: vectorised per-sample shifts and masks, wall-clock cosine schedule using 85% of the budget instead of the 1500-step cap.

Thrown away: shift-conditioned predictor (equivariance does not obviously help a linear probe); swapping SIGReg for VICReg (a setting, not an idea); predicting a codebook/cluster assignment (drifts towards k-means features, rule 2); wider nets or lambda sweeps.

Nothing was scored; only the smoke test was run. Risk in c1: wrong neighbours merge look-alike digits. Risk in c2: EMA target drifts from the SIGReg-shaped distribution.
