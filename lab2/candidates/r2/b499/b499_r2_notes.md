# b499 round 2 notes

Assumption everyone takes for granted: that a deep nonlinear encoder, run once on the clean image, is the right probed code. PCA-16 (one linear map) still beats every JEPA, which suggests the JEPAs lose useful linear variance or carry shift noise.

All three build on the best round-1 objective (b361_c3: disjoint complementary views, predictor told target patches and relative shift, plus a full-image target, SIGReg).

- c1: test-time shift averaging. encode() averages the code over the 9 one-pixel shifts; training adds full-but-shifted targets so those inputs are in distribution.
- c2: linear highway encoder. Learned linear projection plus a gated, zero-initialised MLP residual, giving a PCA-like bias that stays fully learned.
- c3: contiguous block masks. The context is one rectangle and the target is the whole complementary region, so local interpolation can't solve the task.

Discarded: second-moment regulariser (my r1_c2 scored 0.628); 64-d expander heads (all scored around 0.74); kNN cross-image targets (around 0.82); ensembles of two 8-d encoders (halves the training steps per model); a larger SIGReg weight (untested and low prior). Time limit lowered to 0.78 of the budget because the smoke test showed about 2 s of overhead under machine load.
