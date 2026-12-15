# b787 round 2 notes

Round 1 showed one clear winner: targets taken from the clean, full image (the exact input encode() sees) beat symmetric masked-to-masked prediction (0.84-0.86 vs 0.80). All three candidates keep that clean-target core (vectorised views, cosine LR, SIGReg) and each adds one different idea.

- c1: shift-averaged embeddings. encode() averages the learned embedding over all 9 one-pixel shifts, and training targets are shifted clean images, so every averaged input is in-distribution. The point is to cut position nuisance, which a 10-shot probe can't average out.
- c2: mutual-nearest-neighbour latent targets, ramped in late. This revives my round-1 neighbour idea (0.812 on the weak symmetric base) on the strong base, to tighten same-class clusters.
- c3: heterogeneous corruptions (low-res blur, pixel dropout, patch mask) with a corruption-aware predictor. Coarse-to-fine latent prediction should favour shape-level features.

Discarded:
- An anisotropic SIGReg target to give a PCA-like variance ordering. The probe standardises features, so per-dimension scale is useless.
- A conv encoder and affine views. Both scored badly in round 1.
- An expansion projector (0.670).
- Concatenating two 8-d encoders. Diversity gain unclear.
- Probing the EMA teacher. Too close to b175's c3.

The smoke test's wall time (about 5 s for 3 s) is first-call torch overhead. The round-1 files show the same. Warm runs stay under budget.
