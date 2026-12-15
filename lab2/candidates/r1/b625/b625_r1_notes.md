# b625 r1 notes

Anomalies followed in the baseline: (1) it is tested on full unshifted images but never trains on one; (2) the two views share most visible pixels, so prediction is near-copying; (3) positives only ever come from the same image, though the probe needs class structure; (4) one shift for the whole batch and a Python loop per sample (fixed in all three by vectorised per-sample views, time-based cosine LR, no 1500-step cap).

- c1: masked contexts predict the latent of the full image. Test input equals the target branch.
- c2: after warm-up, also predict the latent of a mutual nearest neighbour in latent space (label-propagation idea). Risk: wrong-class neighbours; mutual-kNN and 50/50 mix with self-prediction limit it.
- c3: complementary halves with no shared pixels, mask-conditioned predictor; encode averages 8 fixed half-views (tomography analogy).

Thrown away: wide projector after the 16-d bottleneck (SIGReg ill-posed on a 16-d manifold); replacing SIGReg with a mixture target (elaborate, untestable without probing); EMA target encoder (extra machinery, SIGReg already prevents collapse); test-time shift averaging alone (a tweak, not an idea); pure speed/optimiser tuning as its own candidate.

No accuracy was measured; only the smoke test was run.
