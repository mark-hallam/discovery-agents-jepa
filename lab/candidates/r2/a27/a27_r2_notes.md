# a27 round 2 notes

Reading of round 1: the 0.85-0.86 group shares three things: full time budget with vectorised views, the clean image (what encode() sees) as a target, and either a looser anti-collapse term (moments only) or a linearity constraint (superposition). Imposed decaying spectra (0.80-0.82) and exact whitening (0.28) did not help, so the spectrum should be learned, not forced.

- c1: combine the three best levers (moment reg, mask-aware clean target, superposition). Most likely incremental win.
- c2: rewrite JEPA as a Gaussian channel: maximise coding rate logdet(I+C/eps^2) against prediction distortion. The optimum is water-filling: variance per direction grows with predictability, so the spectrum is learned and marginals stay free.
- c3: drop marginal matching entirely; collapse is prevented by contrastive predictive coding (predicted latent must identify its clean target in the batch) plus MSE on the sphere.

Thrown away: Koopman/linear shift operators (equivariance scored 0.67); test-time shift averaging (similar ideas scored low); pixel-distance isometry loss (would just distil PCA); kNN-neighbour views (0.79-0.82); blur/scale-space views (views changes gave small gains); heavier masking alone (a setting, not an idea).
