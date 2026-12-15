# b521 round 2 notes

The archive says two things help: clean targets (the probe only reads clean images) and neighbour targets (pulling same-class digits together). PCA wins on linear, low-noise structure. I kept clean targets in all three candidates and changed something different in each.

- c1 (invariant theory): the target is the Reynolds average of clean embeddings over all 9 shifts, and encode() uses the same average. The target is exactly invariant and less noisy.
- c2 (CCA): the encoder is a linear map plus a gated small MLP, trained full batch. A linear JEPA between views is CCA, which should beat PCA's variance criterion. SIGReg is rescaled for the batch size.
- c3 (label propagation): the target is the embeddings diffused over a weighted latent kNN graph, which smooths whole clusters rather than one sampled neighbour.

Thrown out: fixed Sobel/HOG input features (too close to the rule-2 boundary), a mixup latent target (no reason it would help the probe), a SIGReg weight sweep (only a setting), stronger affine warps (scored low in r1), and a Sinkhorn/coding-rate prior (r1 scored 0.68 and 0.80).

Smoke: all OK. Wall time is about 5s on a 3s budget, but the unchanged baseline takes 6.7s in the same harness. The extra time is one-off torch warm-up before the loop, and it is small next to a 30s budget.
