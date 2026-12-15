# b188 round 2 notes

Round 1 lesson: clean-target prediction (masked context views predict the embedding of the clean image the probe sees) was the clear winner (0.828 to 0.843). Conditioning the predictor on the shift (r1 c2) destroyed invariance; conv encoders and wide-latent prediction hurt. So all three r2 candidates keep the clean-target MLP core and change one different thing.

- c1 (views): 1-pixel shifts plus patch drops teach little that PCA lacks. Add handwriting-like nuisances (small rotation, scale, shear, sub-pixel shift, stroke gamma) to context views so the 16-d code drops them.
- c2 (target-encoder / averaging): EMA teacher, centroid of three clean views as target, return the EMA encoder, and average embeddings over test-time shifts. Aims at variance reduction for a 10-label probe.
- c3 (objective): I-JEPA-style part-to-part prediction. Context predicts the embedding of its complementary patches (predictor told only which patches), plus the whole clean image.

Discarded: latent nearest-neighbour targets (r1 scored 0.80 to 0.82, risk of confirming early errors); bigger or conv encoders (r1 lower); stronger SIGReg weight sweeps (a setting, not an idea); predicting pixels (breaks rule 1).

Smoke times exceed 3s due to a one-off torch warm-up on the first call (baseline does the same); at a 6s budget all return in about 5s.
