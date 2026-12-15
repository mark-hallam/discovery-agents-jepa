# b679 round 2 notes

Archive lesson: clean-image targets (+0.04) and neighbour targets (+0.015 on top) are the two levers that worked. The neighbour idea was limited by a graph built from a half-trained encoder.

c1: build the neighbour graph from pixels instead. Raw-pixel k-NN on these digits is very pure, and a shift-tolerant distance (min over 9 shifts, a cheap tangent distance) makes it purer, so neighbour targets are useful from step 0 with no warm-up. Latent graph blended in late. Graph only picks targets; the embedding is still the learned encoder.

c2: PCA wins because it is linear. Linear map plus ReZero-gated MLP, and latent mixup (view of a mixed image predicts the mixed latents) to keep the code near-linear in the data.

c3: handwriting nuisances (elastic distortion, morphological stroke width) in the context views, clean targets, and test-time shift ensembling in encode().

Thrown away: projector heads and EMA weight averaging (archive says they hurt); coding-rate regulariser (0.679); Sinkhorn cluster codes; wider embedding then bottleneck; larger encoder (no time); pixel graph Laplacian eigenvectors as targets (too close to a closed-form fit, rule 2 risk).

All three pass smoke. First train() call in a process has about 3 s of torch warm-up; loop stops at 0.8 x budget, so 30 s budget stays well inside 37.5 s.
