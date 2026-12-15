# b364 r1 notes

Anomalies followed in the baseline: (1) it predicts masked view from masked view, yet the probe only sees clean images; (2) the objective only asks for view invariance, never that two different images of one digit sit together, which is what a 10-shot probe needs; (3) an MLP must relearn translation from 1,300 images; (4) one shift per whole batch and a Python masking loop waste the budget (all three candidates use a vectorised per-sample view maker).

Kept:
- c1: masked contexts predict the clean view's latent (3 contexts, 6/16 patches dropped).
- c2: predictor also targets the latent of the batch nearest neighbour after warm-up (graph label propagation borrowed from semi-supervised learning).
- c3: small conv encoder, encode() averages latents over the 9 shifts (group averaging).

Assumption questioned: "the prediction target is the same image". c2 makes it false.

Thrown away: SIGReg in a wide projector space (16-d manifold cannot be isotropic in 64-d, muddled); EMA target encoder (extra machinery, no clear effect in 30 s); weight averaging; mixup in latent space (no clean prediction story); swapping the Gaussian target for a mixture (needs cluster count, close to k-means); tuning lambda (a setting, not an idea).

Not measured: no accuracy was run, only the smoke test. Smoke shows about 3 s fixed overhead, same as baseline.
