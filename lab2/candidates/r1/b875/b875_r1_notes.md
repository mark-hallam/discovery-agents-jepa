# b875 r1 notes

Question asked: what structure is being hoped for rather than built in?

- c1: shift invariance is learned from data in the baseline. Built it in exactly: the encoder is an MLP averaged over the 3x3 shift orbit (Reynolds operator). The task becomes latent completion: heavily masked context predicts the clean view.
- c2: assumption "both views come from one image" dropped. Target is a latent-space neighbour (graph refreshed in training), a diffusion-map style operator, aimed at the 10-label probe.
- c3: non-collapse made exact: prediction loss between Cholesky-whitened batches, instead of a SIGReg penalty; small covariance pin fixes raw output scale.

Shared in all three (a confound to note): vectorised per-sample shifts and masks, no 1500-step cap, cosine learning rate over 80% of the budget, timer started at function entry (the first train() call has 1-3 s of setup overhead, the baseline has it too).

Thrown away: circular-conv encoder with global pooling (invariance to all shifts destroys layout information); EMA target encoder (incremental); patch-token I-JEPA (too slow to tune blind); intensity-scale invariance (digits already normalised); whitening applied inside encode() (too close to rule 2).

Nothing was scored; only smoke tests were run.
