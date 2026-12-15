# C8 prior-art report: virial identity for covariance-regularised JEPA (m22/R2)

The core step, grad_A L times A^T = 0 in a free last layer, is standard (Ziyin et al. 2023 Eq. 30; Chechik et al. 2005; Ponce et al. 2025 Lemma 4.3).

1. **(i)/(ii) and the Remark: PARTLY_KNOWN.** No source states E = (mu alpha/2) K (I + alpha K)^{-1} or E = 2 nu K (I - K). Both are routine matrix calculus, so folklore depth.
2. **(iii), coding-rate consequences: NOT_FOUND.** The bound L_pred < mu d/2 and L_cr = sum psi(kappa_j) are not in the TCR or matrix-information papers I opened. A direct corollary of (i).
3. **(iv), moments-only consequences: PARTLY_KNOWN.** Balestriero and LeCun 2022 (Thm 1) give min L_VIC = alpha (K - ||lambda||^2), and Cabannes et al. 2023 (Lemma 2) give eigenvalues of at most 1. Both hold at the global minimiser only; extending to all output-stationary points is routine.
4. **(v), moments-only level law: PARTLY_KNOWN, close to KNOWN.** Cabannes et al. Lemma 2 gives mu_i = 1 - beta + beta lambda_i. With beta = 1/nu this is exactly kappa = 1 - (1 - r)/nu and threshold r > 1 - nu, at the global optimum.
5. **(v), coding-rate level law: PARTLY_KNOWN.** The formula kappa = mu/(4(1 - r)) - 1/alpha and threshold 1 - mu alpha/4 were not found. The phenomenon (a mode is used only above a correlation threshold, otherwise full collapse) is standard. Given (i), it is one line.

**Overall:** no substantive new mathematics. The defensible novelty is packaging: one architecture-free statement covering every stationary point, saddles included, in terms of each direction's view correlation, plus the exact coding-rate formulas.

**Gaps:** I did not open MCR2, TCR/EMP-SSL, MEC, DirectPred or Shwartz-Ziv's VICReg paper.
