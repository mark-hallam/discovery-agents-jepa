# b645 r1 notes

Observation: the probe has 10 labels per class, so what matters is tight class neighbourhoods, not instance invariance or Gaussian shape. Smoke timing shows only about 25 steps/s here, so the baseline is also compute-starved; all three files vectorise masking, use per-sample shifts and a time-based cosine schedule.

Kept:
- c1 kin prediction (borrowed from kin selection): also predict the latent of a latent-space nearest neighbour, so selection acts on neighbourhoods rather than individuals.
- c2 questions "the embedding must be isotropic Gaussian": SIGReg and prediction move to a 64-d expander; the 16-d code is only standardised.
- c3 part-to-whole: EMA target on the whole image, heavily masked online parts; target matches the test input distribution.

Thrown away:
- Nested/prefix-ordered latents (rate-distortion successive refinement): only rotates an isotropic code, which a linear probe cannot see.
- Mask-ratio annealing, lambda tuning, bigger batch: pushes harder, selects for nothing new.
- Conv encoder: plausible but slower per step at this budget.
- Test-time view averaging: adds cost, unclear gain.

Not measured: no accuracy was run, per the rules. Only smoke tests (all OK). Fixed setup overhead is about 2.7s, loop stops at 85% of budget.
