# b343 round 2 notes

All three build on the strongest round-1 family (masked context views predict the embedding of the clean, shifted image; time-based cosine LR, no step cap), since that matched train and probe inputs and scored 0.829 to 0.836.

- c1: shift-orbit averaging at encode time. Cheap, removes leftover shift sensitivity and noise; few-shot probes reward low within-class spread.
- c2: linear skip path plus residual MLP in the encoder. PCA-16 wins with linear high-variance directions; a linear path makes those easy to keep while the MLP adds invariance.
- c3: extra latent target. The 16-d context embedding must also predict an EMA target's 256-d hidden layer of the clean image, pushing the bottleneck to keep more content rather than only what the 16-d match needs.

Thrown away: neighbour-based cross-image targets (all scored below the clean-target family in round 1); conv encoders and 64-d projectors (scored 0.70 to 0.83, mostly lower); prescribed anisotropic SIGReg spectrum (no principled decay without fitting to data); scaling embeddings to weaken probe regularisation (a probe hack, not a method); dense I-JEPA token prediction (0.587 last round).
