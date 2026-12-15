

Observations: (1) baseline is probed on unmasked images but never trains on one; (2) SIGReg makes all 16 dims equally loud and unimodal, while a 10-shot probe wants clusters; (3) same-image positives select instance-invariant features, not class-shared ones; (4) per-sample Python mask loop and a 1500-step cap waste the 30 s.

Kept:
- c1: clean unshifted image is the prediction target; several heavily masked contexts predict it.
- c2: kin selection analogy. Targets are views of latent-space nearest neighbours (ramped in after warmup), so class-shared features are selected.
- c3: drop the Gaussian-shape assumption; second-moment-only anti-collapse (std hinge + decorrelation).

Shared hygiene in all three (a confound versus baseline): vectorised masking, per-sample shifts, no step cap, time-based cosine LR.

Thrown away: transformation-conditioned predictor (equivariance keeps nuisance info in 16 dims); EMA teacher (changes how hard, not what is selected); wider/deeper encoder; patch-token encoder; pixel-space kNN positives (too close to a fitted, non-learned structure); lambda sweeps; nested dropout.

Nothing was scored; only the smoke test was run.

Timing: smoke runs overshot the 3 s budget because the machine was heavily loaded (the baseline overshot too); the loop stops at 80% of the budget.
