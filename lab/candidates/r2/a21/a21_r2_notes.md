# a21 round 2 notes

Method: arrange existing parts for best effect. Round 1 showed the gains came from separate fixes (filling the budget, per-image shifts, EMA weights, a clean view matching encode(), shift-averaged encoding), each worth about +0.02 and never stacked. The probe standardises each dimension, so only the geometry of the 16 dims matters, not their scale.

- c1: stack all the top round-1 fixes in one run (budget filling, clean+masked pair, EMA encoder, 9-shift averaged encode).
- c2: regroup the encoder as a 16-d representation plus a 64-d projector. Prediction and SIGReg act after the projector, and encode() reads before it (the projector-head effect from SimCLR and VICReg).
- c3: I-JEPA-style arrangement. The context loses a contiguous quadrant or 2 patches, the target is clean, and the predictor is conditioned on the keep mask.

Discarded:
- Multi-view mean targets: scored 0.70-0.72 in round 1.
- Encode-time averaging over masked views: 0.25.
- Extra anti-collapse terms: 0.77.
- Best-checkpoint selection: 0.77.
- Fully complementary context/target partitions: the encoder would never see whole images.
- BatchNorm in the encoder: adds parts rather than rearranging them.
- Tuning lambda alone: too close to round-1 variants.
