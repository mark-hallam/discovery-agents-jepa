# b641 round 2 notes

The round-1 archive suggests two things help: (a) clustered rather than isotropic latents (Sinkhorn prototypes 0.878), and (b) clean-image EMA targets that match what encode() sees (0.84 range). Shift-averaging at encode time is cheap variance reduction.

- c1: exploit. Sinkhorn-prototype JEPA, but the main target is the clean EMA teacher's equal-mass assignment. Encode returns the shift-averaged teacher embedding.
- c2: mean-shift / modern-Hopfield targets. The target is the clean latent moved one soft step toward its local density mode in a full-data teacher bank. This compacts clusters without hard kNN swaps; round-1 kNN swaps reached only 0.82-0.84.
- c3: keeps SIGReg's characteristic-function test but swaps the single isotropic Gaussian for a fixed 20-mode Gaussian mixture. Tests run along the centre directions, because random 1-D projections barely see mixture structure in 16-d.

Thrown away:
- co-training on disjoint pixel halves (loses information at test time)
- product-quantised codes (combinatorial clusters do not fit a 10-class probe)
- complementary-region spatial prediction (round 1 scored 0.766)
- hierarchical multi-K prototypes (too close to c1)
- full-batch Sinkhorn (too close to c1)
- conv encoder (round 1 scored 0.826)
