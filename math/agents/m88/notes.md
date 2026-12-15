# m88 notes

I rebuilt the linear JEPA loss in whitened coordinates. With V = W Sigma^{1/2}, the prediction loss becomes a trace against I - R_s, and any spectral regulariser sees only the eigenvalues of V V^T. A trace inequality then decouples everything into one scalar problem per canonical mode. Second formulation: a parallel Gaussian channel with noise level c_j/alpha per mode, solved by water-filling.

The identity-predictor case alone looked like a combination of known facts (linear SSL = CCA, TCR water-filling), so I asked what assumption is taken for granted: that the predictor is a neutral choice. It is not. Jointly training a linear predictor changes the mode cost from 2(1 - rho) to 1 - rho^2, so selection goes by |rho| instead of rho, and anti-correlated modes move from last to first. For non-symmetric C I could prove only a lower bound in the singular values of R.

Dropped: probe-optimality versus PCA (Kakade-Foster already), universality over all spectral regularisers including Gaussian SIGReg (plausible, not verified), unboundedness at rho = 1 (trivial), a closed form for non-symmetric C with predictor (could not prove), general subspace uniqueness with predictor (too long), few-shot probe risk of the water-filled profile (too complex), stop-gradient variants (dynamics, not minimisers).

Coq covers the scalar core only; the matrix reduction is in the written proof.

Honest risk: novelty. The per-mode calculus is classical; the claim to newness rests on the JEPA-specific statement and the predictor contrast.
