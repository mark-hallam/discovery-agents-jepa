# b917 r1 notes

Assumption everyone takes for granted: two lightly corrupted, overlapping views of the same image are the right prediction problem, and the encoder trained on them transfers to the clean image the probe sees. If false, the baseline learns invariance to masks it will never meet at test time, and its mask channel is never all-ones in training (test input is out of distribution).

- c1: masked contexts predict the latent of the clean image; the probed embedding is the in-distribution target.
- c2: views are complementary patch partitions (zero shared pixels), so prediction cannot be solved by near-identity; test embedding averages 16 fixed in-distribution splits.
- c3: positives need not be the same image; predict the latent of a mined latent nearest neighbour after warm-up, with mask size 0..6 so clean inputs are seen.

All three: vectorised masking, no 1500-step cap, time-based cosine LR, stop at 0.82 of budget.

Thrown away: EMA target encoder (SIGReg already prevents collapse, slow targets waste a 30 s budget); anisotropic SIGReg target to mimic PCA variance ordering (too close to rule 2 spirit, hard to tune blind); conv encoder (slower per step on one thread); wider latent with a 16-d bottleneck (untestable without a probe).

Untested for accuracy by rule; only smoke-tested.
