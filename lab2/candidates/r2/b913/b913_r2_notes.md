# b913 r2 notes

Base: my r1_c2 (0.856, mutual latent-NN clean-target JEPA); each candidate changes one fundamental thing.

- c1 (architecture): PCA, a linear map, beats every MLP. Assumption questioned: the encoder must be a deep MLP. Encoder = linear map + small ReZero-gated residual MLP, plus an EMA of late weights to cut SGD noise.
- c2 (signal processing): the probe is L2-regularised, so SIGReg's 16 equal-variance dims all get the same prior even when some mostly carry nuisance. Encode = average over the 9 one-pixel shifts (test-time group averaging), then a per-dim Wiener gain S/(S+N) taken from agreement between two corrupted views. Diagonal gain only, no fitted projection.
- c3 (computer vision): fixed Sobel/HOG-style edge channels and a weight-shared conv encoder, which gives a shift prior. The filters are fixed, not fitted. It is slower per step (about 800 steps).

Discarded: CCA rotation between views (a closed-form projection, breaks rule 2), random-walk diffusion targets (already tried and scored lower), Sinkhorn cluster codes and coding-rate regulariser (scored low in r1), pixel mixup targets (weak rationale).

Smoke timings were inflated by machine load (load average about 12 on 4 cores). About 1-2 s of fixed overhead followed train().
