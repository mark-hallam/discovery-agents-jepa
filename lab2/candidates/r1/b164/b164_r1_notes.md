# b164 r1 notes

Assumption taken for granted: the two views are symmetric corruptions of one image, and invariance between them is what the probe needs. But the probe embeds clean, unshifted images the encoder never saw, and 10-shot probing needs class clusters, not augmentation invariance. If the assumption is false:

- c1: target is the clean image's latent (the probe's input form); heavily masked, shifted contexts predict it.
- c2: views are complementary patch sets (no shared pixels), predictor conditioned on the target's patch mask; forces whole-digit content.
- c3: positives need not be the same image: after warm-up, also predict the latent of a nearest-neighbour image's view (latent bank refreshed every 100 steps).

All three: vectorised per-sample masks and shifts, no 1500-step cap, warm-up plus cosine LR on elapsed time, stops at 85% of budget.

Discarded: EMA target encoder (LeJEPA's point is not needing one; little time to benefit); non-isotropic SIGReg target to mimic PCA variance ordering (plausible, but probe scaling unknown); wide projector with 16-d bottleneck (rank limits make SIGReg ill-posed); conv encoder (slower per step on one thread).

Nothing was scored: only the 3-second smoke test was run, so all expected gains are untested hypotheses.
