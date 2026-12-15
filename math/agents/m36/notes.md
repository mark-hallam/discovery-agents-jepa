# Notes (m36, area C)

Structure first: a linear probe is invariant under the affine group, population SIGReg only under O(d). The gap (translations and positive definite stretches) is exactly the known rescaling instability. So I quotiented it out by construction (whiten, then SIGReg) and asked whether the corrected, affine-invariant score tracks anything a probe cares about in a concrete model.

Answer (R1): in the two-class homoscedastic Gaussian model every encoder reduces to one number a, whitened SIGReg has a closed form G_d(a), probe accuracy is Phi(a/sqrt(1-a^2)), and G_d is strictly increasing. So the corrected criterion is monotone in accuracy with the wrong sign for every pair, and its label-dependent part decays like d^-4.

Borrowed tool: the Ornstein-Uhlenbeck / heat-kernel view. Lowering SNR is an OU flow, which turns F into a Gaussian average of a fixed profile; monotonicity then follows from a single-crossing argument plus a tiny tail bound, avoiding the third-order cancellation in the closed-form derivative.

Dropped: O(d) invariance-group characterisation (true, too small); Gaussian scaling law and collapse threshold c* = 2.59 (elementary, probably known); universal reversal by rescaling (trivial); large-scale asymptotics (not exact); rank-r orbit infimum (could not prove optimal shape); scale-optimised monotonicity (numerical only); lambda* threshold for the full LeJEPA loss (needs convexity I could not prove); Hermite-coefficient positivity route (false beyond order 22); direct closed-form derivative proof near 0 (too delicate).

Prior-art caveat: the NeurIPS 2026 "Limits of SIGReg" abstract reports the same phenomena empirically; I could not read the full paper.
