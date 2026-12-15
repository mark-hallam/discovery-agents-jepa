# b645 round 2 notes

Observations from round 1: every neighbour-target candidate (0.834-0.855) beat every candidate that changed SIGReg, the encoder or the readout (0.70-0.82). Clean-image targets helped (0.84). So the lever is what the predictor is asked to bridge, not regulariser shape. The probe standardises each feature, so all 16 dims must carry class signal.

c1: the 0.855 kin method fails when kin are wrong-class. Borrow co-training (two independent judges must agree: mutual latent kNN AND shift-tolerant pixel kNN) and co-teaching (drop the 25% highest-loss kin pairs). Changes which pairs are selected.
c2: mean-shift / DeGroot consensus: predict the weighted mean latent of neighbours from a stop-grad bank, and pull clean latents toward it, so digit modes tighten.
c3: Koopman linear predictor on the kin method: relations must be linear in the code, matching the linear probe.

Discarded: population of encoders with selection (too slow for 30 s); predictor output as test-time readout (resembles the 0.725 Wiener readout); conv/shift-orbit encoders (0.70-0.80 in r1); Sinkhorn prototypes replacing SIGReg (removing SIGReg hurt in r1); action-conditioned equivariant predictor (works against the invariance the probe wants).

Scratch files common_head.txt and timing_check.py are helpers only.
