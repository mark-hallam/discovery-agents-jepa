# b389 r1 notes

Law: embedding z = s + n (class signal + view noise). Isotropic SIGReg forces all 16 axes to unit variance, so a 10-shot probe cannot tell signal axes from noise axes; PCA wins because its spectrum is ordered. Per axis, cross-view correlation rho_i = var(s_i).

- c1: train/test mismatch. Probe sees clean images the baseline never encodes. Clean embedding becomes the target; masked (6/16) shifted contexts predict it.
- c2: Wiener gain. Diagonal predictor a_i: loss = sum(1 - rho_i^2), minimised when axes are canonical; optimum a_i = rho_i. Encode returns a_i * z_i. Gain comes from the derivation, not tuning.
- c3: target need not be the same image. Predict latent of a top-3 latent neighbour (label propagation), ramped in after 20% of budget.

All: vectorised per-sample shifts/masks, time-based cosine LR, no 1500-step cap (uses 80% of budget).

Discarded: post-hoc eigen-rotation of embeddings (closed-form, rule 2 risk); EMA target encoder (no collapse problem to fix here); test-time view averaging (shift averaging blurs, masks add noise); anisotropic SIGReg with guessed power-law spectrum (numbers would be guessed); VICReg swap (same isotropy flaw); conv encoder (not fundamental).

No accuracy was measured; only smoke tests run.
