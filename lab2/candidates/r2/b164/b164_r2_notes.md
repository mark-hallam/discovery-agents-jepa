# b164 round 2 notes

Assumption taken for granted: the 16-d output is a point that must be Gaussian, matched by MSE, and read out by one clean forward pass of the last iterate. Round 1 showed the Gaussian part is false (second-moment regularizer scored 0.920), so all three build on that base (b638_r1_c3) and each drops one more piece.

- c1: clean-image target plus multi-view centroid, predicted from three heavily masked contexts. Merges the two best round 1 ideas.
- c2: adds an identification term (predicted latent must select its own target among the batch) to MSE. Encourages between-image separation.
- c3: tail weight averaging plus embedding averaged over the 9 shifts at encode time. Targets variance, which matters with 10 labels per class.

Thrown away: nearest-neighbour targets (three round 1 attempts all near 0.82), complementary views (0.67), projector with regularizer in a wider space (0.72), predictor conditioned on the shift (makes the embedding keep nuisance information), predicting hidden-layer features (collapse risk, no time to tune).

Nothing here was scored by me; only the 3-second smoke test was run.
