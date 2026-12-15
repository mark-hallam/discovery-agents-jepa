# b291 round 2 notes

Round 1 showed one clear signal: clean-target asymmetric JEPA (~0.83) beats symmetric masked views (0.80). All three candidates build on the best version of that (b758_r1_c1: variable 4-10 patch masking, cosine LR) and each changes a different axis.

- c1 (objective/target): the 16-d bottleneck must also predict an EMA target encoder's standardised 256-d hidden features of the clean image. The aim is to make the bottleneck keep as much information as possible, much as PCA does, instead of only what invariance leaves.
- c2 (regulariser): replace SIGReg with a VICReg-style variance+covariance penalty. An isotropic-Gaussian target works against multi-modal class clusters, while second-moment constraints alone still block collapse.
- c3 (variance reduction): dropout, pixel noise on contexts, a Polyak-averaged encoder, and encode() that averages embeddings over the 9 one-pixel shifts.

All three got a time guard that stops early when the next step would overrun the budget. The machine load was high and the smoke runs overshot because of a fixed startup cost.

Discarded: conv encoders and 64-d projectors (scored low in round 1), and neighbour targets (no gain). I also dropped a loss on encoder features that come straight from the pixels, because it was too close to reconstruction (rule 1).
