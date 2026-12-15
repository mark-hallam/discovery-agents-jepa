# b770 r1 notes

Generated ~10 ideas, kept three that change something structural.

Kept:
- c1: assumption "the target is another corrupted view" is false here. EMA target encoder embeds the clean image; three masked contexts (4/6/8 patches dropped) predict it. Lower target variance, harder task.
- c2: tool from graph semi-supervised learning. Mutual k-NN in the learned latent space supplies cross-image prediction targets after warm-up, so same-class images merge. Risk: wrong neighbours (4/9, 1/8) early; mitigated by mutual-only and ramp.
- c3: assumption "embeddings must be isotropic Gaussian" is false for a 10-shot probe. Swapped SIGReg for the MCR2 coding rate (log det) on unit-norm embeddings; four views predict the mean of the others.

All three: vectorised per-sample masks/shifts and a time-based cosine schedule rather than the 1500-step cap.

Thrown away: conv encoder (just a tuning move), wider predictor, lambda sweeps (settings, not ideas), spatial half-to-half prediction (8x8 too small, halves ambiguous), encode-time shift averaging (cosmetic), predictor output as embedding, Sinkhorn prototypes (too close to k-means features, rule 2 risk), larger batch only.

Not measured: no accuracy was run, per rules. Smoke tests only.
