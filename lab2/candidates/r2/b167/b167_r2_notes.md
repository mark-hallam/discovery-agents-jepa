# b167 round 2 notes

Observation from the archive: what helped was (a) a clean target matching what encode() sees, and (b) dropping Gaussianity and adding cluster-forming prototype codes. Hard neighbour targets all plateaued near 0.82; noise-averaging and built-in invariance hurt.

- c1: union of (a) and (b). Two masked views predict each other and the clean image's latent and Sinkhorn code. Lowest-risk candidate.
- c2: questions isotropy. Nested dropout (prefix-of-code prediction) orders dimensions by predictable content; encode() applies a fixed k^-1/2 gain. Only matters if the probe does not standardise features, which I could not check.
- c3: questions the parametric predictor. Kernel regression over other images' clean latents predicts the target, so training selects for few-shot substitutability (soft version of the neighbour idea, with a learned bandwidth).

Thrown away: population of encoders with unsupervised selection (no trustworthy label-free fitness in 30 s); Wiener gain from running predictability statistics (too close to a fitted projection, rule 2); inference-time shift-orbit averaging (training-time version scored 0.703); patch-level I-JEPA (2x2 patches too poor); wide EMA targets again (0.823, no clear lever).

Nothing was scored; only the 3 s smoke test was run.
