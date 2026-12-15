# Prior-art report, cluster C3

Sources: m63/R2 (A, B, C) and m51/R2 (i to iii). Four sub-claims.

1. **Slope lemma** (closed form S_G and S_G' >= -c0, c0 = sqrt(2pi)(1 - 2^(-3/2))): PARTLY_KNOWN. Constant and inequality not found, but S_G is a textbook Gaussian-kernel MMD between two Gaussians (KerJEPA Prop. 1) and the bound is a short calculus exercise. Folklore-level.

2. **Drop rule and rank bound** (directions with mu_j >= lam c0/((1-lam)d) absent from every local/global minimiser; rank <= count below threshold): PARTLY_KNOWN. Not found for SIGReg. Same shape is published for other losses: Drive vs Decay Cor. 3.3 (unstable-mode count bounds rank, local, linearised); Ziyin et al. 2022 Thm 1 and Prop. 2 (per-direction threshold at all stationary points, Gaussian linear model); PEIRA Props 4.1 to 4.4 (threshold on canonical correlations). New content: SIGReg constant, 1/d factor, non-local validity. Ten-line proof.

3. **Competition inequality** (marginal SIGReg gain < c0/d once anything is embedded): PARTLY_KNOWN. The BHEP-proxy workshop paper (ICML 2026, abstract only) states the same effect dynamically. Immediate corollary of item 1.

4. **Counterexample** (d = n = 2, a in [0.77, 0.81]: two unstable modes, global optimum rank one): NOT_FOUND. Drive vs Decay says its count is an upper bound, not a prediction, but only for dynamics. Ziyin et al. show the opposite (count attained) for contrastive losses. The only item with real content; still a 2x2 toy. Reproduced numerically at a = 0.8 (min J = 0.0985, rank 1, c1* = 1.7918).

Caveats: fetch tool truncates at about 120k characters; Drive vs Decay Appendix J (SIGReg), LeJEPA Section 4.2, KerJEPA appendices and the BHEP full text were not readable. m51 misprints kappa as 1.620415 (correct: 1.620401). The brief's arXiv id 2611.31216 is Das and Chaudhari, "LeJEPA Features Are Not Isotropic, and Should Not Be".
