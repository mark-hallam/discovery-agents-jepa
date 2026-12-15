# b868 round 2 notes

Scaffold: the best round-1 recipe (b913_r1_c2: masked+shifted contexts predict the CLEAN embedding of the image or a mutual latent nearest neighbour). Clean targets and neighbour targets both helped, so each candidate keeps them and changes one fundamental thing.

- c1 (data-use): the neighbour graph's weak point is the warm-up, when the latent space is still random. Tangent/registration distance from classic digit recognition (min over 9 one-pixel shifts) gives a good mutual-kNN graph from step 0; latent graph takes over at mid-training, falling back to pixel neighbours.
- c2 (architecture/target): Reynolds operator from invariant theory. Embedding = encoder averaged over the 9 shifts of the clean image, used as target (3 sampled shifts) and at test time. Exact shift invariance, less noise.
- c3 (views): Simard elastic distortion + small affine on one context view, so the clean code must absorb handwriting-style variation.

Thrown away: conv encoder (15x slower per step on a loaded CPU, too few steps); Polyak/centroid targets (my r1 c3, 0.777); cluster/coding-rate regularisers (0.796, 0.679 in archive); 64-d projector (0.817); probe-scale tricks (verifier standardises features, so scale is irrelevant); snapshot ensembles (budget).
