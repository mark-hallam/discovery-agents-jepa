# b291 r1 notes

Nothing here was scored; only the 3-second smoke test was run, so every expectation below is a guess.

Shared changes in all three (not the idea itself): vectorised patch masking, no 1500-step cap, warm-up plus cosine learning rate driven by elapsed time, stop at 85% of budget.

- c1: masked views predict the clean image's latent; SIGReg on clean embeddings. Reason: the probe only ever sees clean images, while the baseline regularises masked ones.
- c2: half of the positives are latent nearest neighbours (top-4, refreshed about 15 times after 25% of the budget). Reason: few-shot probing rewards class clustering. Risk: early wrong neighbours merge classes (4/9, 3/8).
- c3: prediction and SIGReg in a 64-d projector space, 16-d BatchNorm bottleneck is the embedding. Reason: isotropy and invariance pressure may discard probe-useful variance. Risk: bottleneck is less constrained, could be lower rank.

Thrown away: conv encoder (extra confound, CPU cost unclear); EMA target network (clean-target stop-gradient in c1 covers the asymmetry more cheaply); VICReg-style covariance term instead of SIGReg (drifts from the LeJEPA setup); standardising or whitening outputs on X (rule 2); multi-crop with 4+ views (a setting, not an idea).
