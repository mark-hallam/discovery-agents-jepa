# b336 round 2 notes

Base: my r1 c3 (0.869): OT/Sinkhorn prototype codes + second-moment regulariser instead of SIGReg. It edges past PCA-16 on 2 seeds only, so each r2 candidate keeps that core and attacks a different remaining weakness.

- c1 (target-encoder): the probe sees clean images, training sees only masked ones. A slow EMA teacher embeds the clean shifted image; masked views predict its latent and code; the student also embeds clean images. Merges the second-best r1 family (clean target, 0.836) with the winner.
- c2 (data-use): instance identity is still a valid solution with 1,300 images. Latent kNN targets are added as code targets, where balanced OT codes should make neighbour pulling cluster-level rather than smearing.
- c3 (views): principle-first. Writer variation (rotation, scale, shear, stroke weight) is what PCA wastes dimensions on; an asymmetric deformed view makes prediction demand invariance to it.

Thrown away: Rao-Blackwell multi-view targets (scored 0.74 in r1), exact whitening (0.77), Reynolds shift-averaged encoder (0.70), more prototype heads (a setting, not an idea), test-time shift averaging (stacks on anything; kept for later), latent mixup (no principle).

Smoke: fresh-process torch start-up adds ~2.5 s (baseline too).
