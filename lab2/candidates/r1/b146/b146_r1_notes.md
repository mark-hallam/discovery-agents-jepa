# b146 r1 notes

Diagnosis of the baseline: it never sees a clean image in training but is probed on clean ones; its target is a single noisy view; the per-sample mask loop and the 1500-step cap waste the budget; an isotropic Gaussian prior on the 16-d code fights class clusters. All three files share vectorised per-sample shifts and masks plus a time-driven cosine LR.

Kept:
- c1: masked contexts predict the CLEAN image latent (probe-time distribution), variable mask ratio.
- c2: break "target is the same image": predict a mutual nearest neighbour's latent (single-cell MNN matching), after warm-up.
- c3: break "the prior lives on the output": predict and SIGReg in a 64-d expander, leave-one-out mean target over 4 views (Rao-Blackwell), light VICReg term on the code.

Thrown away: EMA teacher (SIGReg already stops collapse, adds lag in 30 s); conv encoder (too slow on one thread, not fundamental); transformation-conditioned predictor (keeps nuisance info the probe does not want); test-time view averaging (changes the probe input, small gain); per-dimension standardising of outputs (too close to fitted whitening, rule 2); bigger lambda sweeps (a setting, not an idea).

Nothing was scored; only the smoke test was run.
