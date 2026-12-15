# b770 round 2 notes

Probe standardises features, so embedding scale is irrelevant; what matters is cluster geometry of clean-image embeddings.

Round-1 signal: discrete OT codes (0.878) and clean-image EMA targets (0.842-0.844) were the two levers that helped. My own MCR2 swap of SIGReg (0.759) failed, likely because it dropped distribution matching entirely.

- c1: combine the two levers. The EMA teacher codes the clean image with Sinkhorn; masked views predict that code. Shift-averaged teacher at encode time.
- c2: the assumption under SIGReg is "one Gaussian". Keep the Epps-Pulley characteristic-function test (it works) but test against a learned, annealed Gaussian mixture with unit total covariance. Anti-collapse stays, clusters are rewarded.
- c3: spectral graph theory. The spectral-contrastive loss replaces SIGReg; its optimum is the top eigenvectors of the augmentation graph. Late mutual-kNN edges make it Laplacian eigenmaps on the data manifold.

Thrown away: product-quantised prototypes (too close to c1), latent mixup equivariance (encourages linearity, hurts clusters), blur/multi-scale views (augmentation tweak only), conv encoder (round 1 showed no gain), more prototypes or temperature sweeps (settings, not ideas).
