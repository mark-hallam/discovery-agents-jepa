# C10 prior-art report: scalar population LeJEPA on a binary latent

Agents m47, m91 and m60 state the same result; their thresholds agree, giving lam_c(1/2) = 0.5524. Quadrature confirms v* = 0.59412 and S_min = 0.026854.

1. **Two-atom closed forms of SIGReg and L_pred, plus the 1/N batch bias: KNOWN.** A direct specialisation of the BHEP/Epps-Pulley formula and its fixed-alternative limit (Ebner and Henze review, Eqs. 2.11 and 2.12; Baringhaus and Henze 1988). It also follows from KerJEPA's SIGReg = Gaussian-MMD identity (Thm 1, Prop. 1). Textbook.

2. **Pure-SIGReg optimum v* = (6/7) ln 2, S_min = 0.02685, not unit variance: PARTLY_KNOWN.** The constant appears nowhere I looked. It is the equal-weight two-point Gaussian-kernel MMD quantiser of N(0,1), a one-line derivative. arXiv 2607.26924 reports numerically that SIGReg pulls cluster variance to about 0.6 (Sec. 3.2, Fig. 2a). Das and Chaudhari (2611.31216) argue qualitatively that SIGReg does not reach isotropy. Folklore-level.

3. **Finite-N shift (4/7) ln(1 - 1/N): NOT_FOUND.** A routine corollary of 1 and 2.

4. **Global collapse threshold lam_c(p) = 8p/(8p + sqrt(pi)(2 sqrt2 - 1)) and full minimiser classification: NOT_FOUND.** No opened source gives any threshold in the SIGReg weight:
   - Klindt et al. only say empirically that lam = 0.5 collapses.
   - LeJEPA, UR-JEPA and VISReg assert or simulate anti-collapse behaviour.
   - Drive vs Decay is linearised (App. J unread).

   The threshold is a slope at v = 0. The real work is the global part (cosh symmetrisation, far-region bound). A clean, Coq-checked worked example, modest in depth, limited to d = 1 and two atoms.

Limits: I could not read the full texts of 2611.31216, "Limits of SIGReg" or the ICML BHEP-dynamics paper. I did not open the kernel-quadrature literature or Henze and Wagner 1997.
