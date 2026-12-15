# b237 r1 notes

Anomalies followed in the baseline:
- encode() feeds clean, unmasked, unshifted images, yet training never sees one (train/test mismatch).
- The shift is one draw per batch, not per image; the mask uses a Python loop and steps are capped at 1500, so most of the 30 s is unused.
- Each target is a single noisy view.

All three files share plumbing fixes: vectorised per-sample shift and mask, time-based cosine LR over 85% of the budget.

Kept:
- c1: asymmetric JEPA, masked context predicts the clean image's embedding; SIGReg mainly on clean embeddings.
- c2: nearest neighbour in the learned latent space as an extra "view" after warm-up (graph diffusion picture; questions "views must share an image").
- c3: Rao-Blackwellised target, 4 views each predict the leave-one-out centroid; SIGReg on the per-image mean only.

Thrown away:
- EMA target encoder: machinery, no clear anomaly it fixes.
- Bigger/conv encoder: a tweak, not a fundamental change.
- Dropping SIGReg for VICReg-style variance terms: same effect, different dress.
- Pixel-space kNN positives: too close to a closed-form data trick (rule 2).
- Test-time view averaging at encode: plausible but stacks effects.

Untested: no accuracy measured (rule 6); only smoke tests and timing on random data. First torch call adds 1 to 3 s warm-up, well inside the 1.25x limit at 30 s.
