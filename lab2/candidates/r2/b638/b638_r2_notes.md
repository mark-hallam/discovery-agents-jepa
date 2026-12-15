# b638 round 2 notes

Assumption everyone takes for granted: the embedding should match a fixed isotropic Gaussian shape (SIGReg). r1-c3 dropped it (second-moment-only regularizer) and scored 0.920, far above every SIGReg variant, so all three candidates keep that regularizer and each tests a different second assumption.

- c1 (views): both views equally corrupted. Clean unshifted image is the target; two masked shifted contexts predict it. The clean-target idea gave a modest gain under SIGReg (0.84 vs 0.80); here it is combined with the winning regularizer.
- c2 (encode/weights): encode() embeds one input from the last iterate. Average the encoder over the 9-shift orbit at encode time and return a tail Polyak average. Aims to cut seed variance, since 0.920 rests on only 2 seeds.
- c3 (objective): no-collapse is all the regularizer should ask. Add cross-view prediction in a learned 40-prototype assignment space with a mean-entropy term, to push cluster structure directly.

Discarded: nearest-neighbour targets (all scored about 0.82 in r1); complementary-half views (0.82 and 0.67); a 64-d projector (0.72); uniformity-on-sphere loss (too close to c3, and normalising the output changes probe scale); a bigger encoder (fewer steps in 30 s).

Timing: under heavy machine load the first step adds about 2.5 s of overhead. At 30 s that comes to about 28.5 s, inside the 37.5 s limit.
