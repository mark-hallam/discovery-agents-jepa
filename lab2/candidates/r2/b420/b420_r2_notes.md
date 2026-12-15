# b420 round 2 notes

All three build on the round-1 winner pattern (masked, shifted contexts predict the embedding of the clean image, so the loss shapes the test-time input), using b758_r1_c1 as the base since it scored highest (0.836).

- c1 (architecture): add a learned linear skip from mask-normalised pixels to the 16-d output. PCA-16 wins on linear variance structure; a residual linear path lets the encoder keep it cheaply while the MLP learns completion features.
- c2 (objective/predictor): each context also predicts, via a mask-conditioned predictor, the embedding of its own complement view (the hidden patches). This pushes the code to carry stroke/location content rather than only invariant identity, countering information loss from invariance.
- c3 (masking + test-time views): I-JEPA-style contiguous block contexts (halves, 3x3 corners, crosses) mixed with random drops, and encode() averages embeddings over the 9 one-pixel shifts.

Discarded: conv encoders and 64-d projector heads (both scored low in round 1); nearest-neighbour cross-image targets (round-1 gains were small or negative); EMA target (no clear gain over the same-encoder target); standardising embeddings with training-set statistics (too close to fitting a whitening on X).

Scratch files base.py and scratch_time.py in this folder are not candidates.
