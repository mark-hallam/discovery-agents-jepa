# b341 round 2 notes

All three build on the strongest round-1 idea (0.843): masked, shifted context views predict the embedding of the CLEAN image, which is exactly what the probe sees. Each then questions one further assumption.

- c1: SIGReg forces every 1-D projection toward N(0,1). A good 10-class few-shot embedding is a multimodal cluster mixture, so a Gaussian target fights it. It is replaced with a second-moment-only anti-collapse term (std hinge plus covariance penalty).
- c2: PCA (linear) beats every JEPA so far. The encoder gets a learned linear shortcut, and its MLP branch is zero-initialised so it only adds nonlinear corrections.
- c3: The target is no longer only the image itself. After warm-up it blends in the stop-gradient mean clean embedding of 5 latent nearest neighbours, which tightens clusters.

Timing fix: t0 now starts at train() entry, because setup overhead was 1.5 to 2.3 s on a loaded machine. Training also stops two worst-case step times early.

Discarded: pixel-space neighbour views (scored 0.786 in r1), equivariant or shift-conditioned predictors (0.66 to 0.76), complementary-mask views (0.68 to 0.79), and lowering SIGReg weight alone (one setting of an idea, not a new one).
