# a77 r1 notes

Why the baseline loses to PCA-16 (my guesses): few steps (a slow per-sample Python masking loop and a 1500-step cap); no easy route to the near-linear directions PCA exploits; training views differ from the clean probe input; a noisy single-view target.

All three use vectorized per-sample views, 80% of the budget and a cosine LR, so they differ only in the idea.

- c1: linear skip plus a residual MLP encoder; per-sample masking of 2 to 8 patches.
- c2: masked context plus mask predicts the EMA target's embedding of the clean image; SIGReg on clean embeddings. The target matches the probe input.
- c3: 4-view LeJEPA centroid target (2 global, 2 local views); embeddings averaged over 9 shifts at encode time.

Discarded: a purely linear encoder (too close to a fitted projection), per-patch transformer prediction (too slow for 30 s on one CPU), and tuning lambda alone (only a setting).

Timing: smoke shows about 2 s of fixed overhead (the baseline too). At 30 s, train() took about 29 s at 85%, so I set 80%.
