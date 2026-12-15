# b751 round 2 notes

Principle: the ideal 16-d code is invariant to writer style and distinguishes digit identity. The probe standardises each dimension (StandardScaler in the harness), so tricks that only rescale directions (Wiener shrinkage, r1 0.725) are undone; what matters is which subspace and what cluster geometry the encoder learns.

c1: the given dropped is that masking is the right view family. Test-time nuisance is writer variation, so views are affine warps plus stroke thickening/thinning, predicting the clean-image latent.

c2: neighbour targets were the best r1 stepping stone (0.855, 0.843). Replace a hard random neighbour with a mean-shift target: the Sinkhorn-balanced kNN barycentre (optimal transport removes hubness).

c3: prediction should commute with partition: the mean of the latents of 3 disjoint parts predicts the whole's latent, so features must be additive evidence from every region.

Thrown away: action-conditioned predictor (keeps shift info the probe does not want); test-time shift averaging (Reynolds scored 0.699); latent rescaling (undone by the scaler); encoder ensembles (can't align them, not JEPA); a linear/CCA predictor (only a patch); temperature-annealed masking (a schedule tweak).
