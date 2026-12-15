# C7 prior-art report: linear JEPA with a coding-rate or moments-only regulariser

**Bottom line.** None of the sources I opened states any of the exact theorems. But the core result (S1 to S3) is a short composition of two classical facts:
- the SFA/CCA generalised eigenproblem of (D, Sigma), which gives the subspace. Van Assel et al. (2505.12477, eq. 12) and linear SFA solve it under a hard whitening constraint.
- MIMO log-det water-filling (Telatar, Sec. 3.2), which gives the variances. Substituting Q' = M^{1/2} V^T V M^{1/2} turns the Lagrangian JEPA loss into the same problem with per-mode noise m_i/alpha, which gives v_i = (level/m_i - 1/alpha)^+.

CorInfoMax (NeurIPS 2022) uses essentially this loss in practice but does not solve it in closed form. The Gaussian information bottleneck (Chechik et al. 2005, Thm 3.1) has the same phenomenon with different constants: CCA modes switch on at per-mode thresholds.

| Sub-claim | Verdict | Depth |
|---|---|---|
| S1 closed form, spectrum, row space (identity predictor) | PARTLY_KNOWN | routine corollary |
| S2 threshold rho > 1 - mu alpha/4, collapse, unbounded at rho = 1 | PARTLY_KNOWN | one line from S1 |
| S3 CCA versus PCA; isotropic noise gives rescaled PCA | PARTLY_KNOWN | textbook |
| S4 trained predictor: cost 1 - rho^2, ranking by abs(rho), r_B >= r_A, examples | NOT_FOUND | modest; most quotable part |
| S5 rotation counterexample (non-symmetric C) | NOT_FOUND | d = 1 calculation |
| S6 critical coupling mu alpha = 2: coding rate equals Gaussian MI | NOT_FOUND | algebraic identity |
| S7 moments-only (VICReg-type) analogue | PARTLY_KNOWN | Balestriero and LeCun 2022, Thm 3 |

**Nearest JEPA-specific work.**
- PEIRA (2605.17671): thresholded canonical directions under a ridge predictor, with a different filter and no log det.
- Drive vs Decay (2610.02344): local escape thresholds, with no log det.

**Assessment.** Sub-claims S4 to S6 are the only ones not found. Even those would read as an exercise to a specialist. Present the cluster as a clean worked corollary that connects JEPA to SFA/CCA and log-det water-filling, not as a new theorem.

**Limits.** I did not open MCR2 or its global-geometry paper, TCR/EMP-SSL, MEC, Littwin et al., the Koopman JEPA paper, or the dynamical components / past-future IB papers. Several long pages were read only in their first 100k characters.
