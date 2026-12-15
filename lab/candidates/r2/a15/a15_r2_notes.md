# a15 round 2 notes

Budget audit: one training step is ~8 ms (views <0.5 ms, SIGReg ~0.5 ms), so a 24 s wall-clock run gives ~3000 steps. Compute is no longer the bottleneck once the step cap is gone; the remaining spend should go to inductive bias and to making the training signal match the probe-time input.

- c1: consolidation. Every round-1 line item that beat baseline (wall-clock cosine, EMA encoder, per-image shift, clean view + 2->6 masking ramp, shift-averaged encode, early dynamo import), in one file.
- c2: spend the parameter and FLOP budget on a small conv front-end (16 ch, ~0.03 s/step, ~800 steps) instead of a dense MLP. Weight sharing brings translation structure the MLP has to learn from 1300 images. Note: clean-view embeddings have a small std (~0.3).
- c3: complementary-region JEPA. The context predicts the complement's latent and the whole-image latent through a predictor conditioned on a patch code. Closer to I-JEPA than near-duplicate views.

Discarded: multi-view mean targets (scored badly in r1), VICReg stacking (0.772), best-checkpoint selection (0.771), rescaling the embeddings to game probe regularisation (not a learning gain), and a wider conv (32 ch, 77 ms/step, too few steps).
