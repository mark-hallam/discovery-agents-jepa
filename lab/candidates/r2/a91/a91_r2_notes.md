# a91 round 2 notes

Principle: the ideal embedding is invariant to occlusion/shift, is consistent with the clean input encode() sees, and keeps the multi-modal class structure plus a PCA-like variance spectrum a 10-shot linear probe uses. Round 1 says three things help: a clean-image target (+0.05), dropping SIGReg's Gaussian-marginal pressure (+0.06), and superposition prediction (+0.065). All three new candidates use the clean-target asymmetric JEPA as a shared base.

- c1: combine all three wins (clean target, superposition, moment-only regulariser). Most likely to beat PCA-16.
- c2: tool from MDS. An isometry (stress) anchor replaces whitening as the anti-collapse term, so the spectrum stays PCA-like instead of equalised. JEPA adds invariance.
- c3: tool from ICA. Flip SIGReg's assumption: reward non-Gaussian marginals (negentropy) after whitening, so clusters are favoured, not penalised.

Thrown away: neighbour-swap views (scored low in r1), equivariant conditioning (0.667, my r1), group-averaged encoders, exact whitening (0.28), linear skip encoders, anisotropic SIGReg (0.817, my r1), coding-rate (log-det) regulariser (too close to whitening), EMA target encoder (a trick, not a principle), and test-time view averaging (scored 0.536).
