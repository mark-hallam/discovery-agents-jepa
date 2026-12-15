# b554 round 2 notes

Taken-for-granted assumption: the encoder must be a deep nonlinear MLP whose single forward pass, made invariant to the corruptions, is the representation. PCA (linear, keeps all information, no invariance) beats everything, so each candidate attacks one part of that.

All three keep the round-1 winner's core (masked/shifted context predicts the CLEAN image's latent, SIGReg on clean latents, vectorised views, time-based cosine LR).

- c1: linear encoder path + gated nonlinear residual (gate starts at 0.1). Near-linear code, nonlinearity only where prediction pays.
- c2: predictor conditioned on the corruption (dropped-patch map + shift one-hot), so the encoder need not be invariant and can keep "where" information, closer to PCA's richness. Masking 4-10 patches.
- c3: representation = mean of the encoder over the 9-shift orbit, used both as JEPA target and in encode(); probed code is shift-invariant by construction.

Note: the probe standardises each dimension, so per-dimension variance shaping (anisotropic regularisers) is undone at probe time; dropped those ideas. Also threw away: projector heads (scored low in round 1), second-moment regulariser (low), a 2x8-d encoder ensemble (no clear reason to win), more neighbour-target variants (already explored at 0.83-0.84).
