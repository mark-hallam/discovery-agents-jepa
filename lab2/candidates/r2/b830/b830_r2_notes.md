# b830 round 2 notes

Starting point: the best stepping stones were clean-target masked prediction (0.830-0.833) and neighbour targets (0.822-0.828). PCA-16 winning suggests two things a 10-shot probe likes: a decaying variance spectrum (signal axes large, noise axes small) and low nuisance variance. SIGReg's isotropy assumption fights the first.

- c1 (regularizer): SIGReg on an inner code u; probed z = s*u with learned fixed-volume per-axis scales. Prediction loss in z gives water-filling s_i^2 ~ 1/error_i, so a PCA-like spectrum emerges from prediction, not from fitting.
- c2 (data-use + invariance): clean-target JEPA + mutual shift-tolerant neighbour contexts + 9-shift orbit averaging at encode time.
- c3 (architecture): linear-first ReZero encoder, MLP branch gated from 0 with heavier weight decay.

Discarded: Oja/GHA learned PCA (too close to rule 2); log-det coding rate (failed in r1, 0.755); 64-d projector (failed 3 times, ~0.76); EMA teacher orbit targets (0.810); L2-normalising embeddings (changes probe scale, unclear direction); bigger encoder only (a tuning knob, not an idea).

Timing: the machine was heavily loaded during smoke tests (load ~11 on 4 cores), so the 3s smoke ran 3.1-3.5s; fixed overhead, safe at 30s.
