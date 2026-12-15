# b637 round 2 notes

Round 1 signal: two moves helped most. Neighbour-as-view (0.855) supplies the real symmetry (same digit, other writer); clean-whole targets (0.84) remove the train/test input mismatch. Hard-coding shift invariance (conv 0.798, Reynolds 0.699) hurt, so exact shift invariance is not the missing structure.

- c1: combine both. Heavily masked part predicts the clean latent of self or a kNN kin; light two-view term against a neighbour view kept from r1 c2.
- c2: the real handwriting transformation group (small rotation, scale, shear, one-pixel translation, stroke width by grey morphology) generates the views, and the views predict the clean latent. Augmentation sits in the views and is not built into the encoder, so the test input keeps its full information.
- c3: drop MSE-only scoring. An InfoNCE retrieval term checks that each prediction identifies its own clean target in the batch. MSE and SIGReg stay.

Thrown away: test-time shift averaging (helped nowhere in r1 and costs information); Fourier-magnitude input (a version of the failed invariance idea); expander or Wiener readouts (scored 0.75 and 0.73 in r1); replacing SIGReg with moment-only losses (0.78 and 0.82); cluster-assignment targets (risk breaking the latent-prediction rule).
