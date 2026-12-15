# m22 notes

In whitened coordinates the loss is tr(V M V^T) - (mu/2) log det(I + alpha V V^T), which splits into a pairing step (trace inequality) and a scalar problem per mode. That gave R1: reverse water-filling v_j = max(0, mu/(2 m_j) - 1/alpha) over predictability modes, one law for complete collapse (mu alpha <= 2 m_1), under-used dimensions (rank = number of modes below threshold) and the PCA comparison (identical subspace under isotropic view noise, affine spectrum).

The assumption I questioned was that the result needs linearity. The first-order condition under output rescaling (a virial argument borrowed from physics) needs only a free last linear layer. That gave R2: E = (mu alpha/2) K (I + alpha K)^{-1} at every stationary point, so the loss there depends on the embedding spectrum only, and the water-filling law reappears in embedding coordinates for any architecture; the VICReg-style analogue is E = 2 nu K (I - K).

Dropped: regulariser-independence of the subspace for general spectral regularisers (too close to known CCA results); free-predictor variant (cost 1 - rho^2, only derived for symmetric cross-covariance); "JEPA beats PCA for probes" (false in general, positive part known); benign-landscape theorem (not proved in time, conjecture only); finite-batch Wishart bias (no closed form); Gaussian information bottleneck equivalence (analogy only).

Unclaimed observation: with a free tanh trunk on finite data the coding-rate loss ran to minus infinity (the nonlinear face of R1(d)).

Proofs use classical tools; novelty is moderate. Coq covers scalar cores only.
