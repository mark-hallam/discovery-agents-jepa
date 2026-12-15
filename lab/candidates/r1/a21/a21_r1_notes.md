# a21 r1 notes

Profile: rearrange existing parts, add none. Three levers: context vs target roles, how budget and loss weights are spread, and probe-time presentation.

Key observation: the encoder trains only on masked views (12 of 16 patches kept) but encode() feeds an unmasked, unshifted view with an all-ones mask that it never saw. That presentation gap is the most likely reason it trails PCA-16.

- c1 (views): two masked context views predict a clean target view (encode-time presentation); SIGReg weighted toward the clean embedding.
- c2 (optimisation): remove the 1500-step cap (about 70 steps/s, so the cap binds), wall-clock warmup + cosine LR at 2e-3, SIGReg weight front-loaded.
- c3 (presentation): training unchanged; encode() averages over clean view + 9 shifts x 3 fixed masks.

Discarded: standardising embeddings with statistics fitted on X (too close to whitening, rule 2); larger embedding or extra heads (adds inventory, off-profile); EMA target encoder (new part); raising lam alone (a setting, not an idea).

Timing note: first optimiser step costs about 3 s under the current machine load, so the smoke test shows ~6 s for a 3 s budget for the baseline too.
