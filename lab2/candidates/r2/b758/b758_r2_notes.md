# b758 round 2 notes

Round 1 showed one clear winner pattern: masked context views predicting the CLEAN target embedding (0.829-0.836 across five agents). Symmetric conv+projector variants were mixed (0.70-0.83); the one that worked had a non-affine BatchNorm on the 16-d code. Neighbour/cross-image targets helped a little but less than the clean target.

- c1: combine the clean-target objective with the conv encoder + BatchNorm code (the two best round-1 families never met).
- c2: same objective as my best (0.836), but read out a better encoder: weight averaging over the second half of training plus 9-shift test-time averaging in encode(). Cheap noise reduction aimed at the 10-shot probe.
- c3: I-JEPA-style conditioned predictor (told visible patches and both shifts), so the encoder is not forced to discard position/partial-stroke information through invariance.

All three use a step-time guard to stop inside the budget; the shared machine is heavily loaded (smoke overshoots 3 s by about 2-3 s, as the baseline does), so training uses only 80-82% of the budget.

Discarded: neighbour targets on top of clean target (small gains in r1, noisy); 64-d projector (two of three r1 tries scored about 0.70); EMA target encoder (b327/b420 r1 no better than shared encoder); larger embedding then pooling (breaks the 16-d spirit).
