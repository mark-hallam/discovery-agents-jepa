# b296 round 2 notes

Round 1 lesson: the winners (0.84-0.85) all fixed the train/test mismatch (the clean image is the target) or used disjoint, position-conditioned prediction. Expander heads and non-Gaussian regularisers lost.

Assumption challenged: that the clean-target JEPA's views are already the right nuisances, and that the code is one forward pass of an MLP's last iterate.

- c1: style-augmentation contexts (rotation, shear, scale, thickness, contrast, sub-pixel shift) plus masking predict the clean latent. This targets the actual within-class variation of handwriting, which PCA keeps but a 10-shot probe suffers from.
- c2: builds on the best r1 (b361_c3, disjoint and conditioned) and adds a shifted-to-clean term. The encode output is a "posterior mean": Polyak-averaged weights, with the clean latent averaged with the predictor's estimates from 8 shifted copies. The predictor is part of the JEPA, so it is used at test time.
- c3: a weight-shared conv encoder (image and mask as channels) in place of the MLP, with masked/shifted to clean prediction. Gives more inductive bias per unlabeled image.

Discarded: a wider SIGReg-free target, a k-NN positive (r1 scored low), a larger embedding plus projection (rule 5), and test-time augmentation with no predictor (subsumed by c2).

Timing: the smoke test overshoots on this loaded machine (load average about 11), as the baseline does. That is fixed startup cost, so the train fraction is set to 0.76.
