# b237 round 2 notes

Anomaly followed: the round 1 winner (second-moment regulariser + Sinkhorn prototype codes, 0.869) still never trains on a clean image, and it puts all invariance pressure directly on the probed layer. All three candidates keep its regulariser and codes and change one thing each.

- c1: adds a clean view as a third target for both masked views (latent and code). Combines the two strongest round 1 effects.
- c2: the assumption nobody questioned is that the loss lives in the probed space. Prediction, codes and decorrelation move to a 64-d expander; the probe reads the 16-d layer before it.
- c3: shift is a group, so integrate it out exactly. Target = mean clean embedding over the 9-shift orbit; encode() returns the same orbit mean.

Thrown away: neighbour targets (five round 1 attempts all stalled near 0.82); sampled multi-view mean targets (0.74, noisy and masked); training-time Reynolds encoder (0.70); latent noise injection as channel coding (speculative, no clean test); snapshot ensembles (cannot fit in 16 dims); BatchNorm output with recalibration on X (too close to fitted whitening, rule 2); weight EMA (a tweak, not an effect).

Nothing was scored; only the smoke test was run.
