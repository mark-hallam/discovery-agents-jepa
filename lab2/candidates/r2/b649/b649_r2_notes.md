# b649 round 2 notes

Key fact: the probe standardises each embedding dim on the 100 labelled points, so per-axis scaling (Wiener gains, spectrum shaping) is erased. Only which information sits in the 16 dims, and its geometry after whitening, matters. All three build on my best r1 (0.850: complementary-half views, clean-image target, second-moment-only regulariser).

- c1: linear path + zero-init nonlinear residual (heavier decay) + EMA weights. A linear map already gets 0.867; start there and let prediction buy nonlinearity.
- c2: shift-group invariance by construction. Target = Reynolds average over shifted clean copies; encode() = exact 9-shift average.
- c3: anti-SIGReg. Under a whitening constraint, the class-separating directions are the most non-Gaussian, so reward FastICA log-cosh negentropy on the clean latent (ramped in).

Thrown away: spectrum-shaped covariance targets and Wiener gains (killed by StandardScaler); neighbour prediction (r1 group scored 0.82-0.83); t-SNE-style neighbour preservation as anti-collapse (would make the non-JEPA term do the work); per-image contrast normalisation (minor patch); full-batch steps (fewer steps, unclear gain); averaging several encoders (no alignment across seeds).

Smoke runs took about 5-6 s for a 3 s budget, but the unchanged baseline took 4.9 s at the same time. The machine was heavily loaded (load average about 17 on 4 cores), so the overrun is likely per-step overhead from the load, not these files.
