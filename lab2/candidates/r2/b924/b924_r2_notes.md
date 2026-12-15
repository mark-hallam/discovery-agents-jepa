# b924 round 2 notes

The archive suggests two things work: discrete, equal-mass targets (Sinkhorn prototypes, 0.878) and getting relations between images into the target (clean EMA target 0.842, latent kNN targets 0.844). My own round-1 ideas (affine warps, clean target alone, complementary halves) scored low, so I dropped them.

- c1: prototype codes come from an EMA teacher on the clean image, with three granularities (12/30/80). The teacher's BatchNorm is recalibrated on clean images at the end.
- c2: the winner's batch Sinkhorn becomes a dataset-wide transport plan, then gets heat-diffused over the latent kNN graph (label propagation), and ramped into the targets.
- c3: no learned prototypes. The dataset itself is the bank, and the predictor must match the teacher's neighbour-similarity distribution (t-SNE style relational target).

Thrown away:
- shift-averaged encode: Rao-Blackwell scored only 0.826
- conv encoder: too slow for the budget
- MCR2/coding rate: scored 0.759 and 0.824
- spatial complementary prediction: 0.766
- bigger mask ratios alone
- a kNN-target variant of the winner: c2 subsumes it
- a Gaussian-mixture SIGReg replacement: too risky to tune blind

Risk: none of these was tuned beyond smoke tests (no accuracy measured, per the rules).
