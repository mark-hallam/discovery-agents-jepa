# C9 prior-art report

Claim file: m13/R2. Setting: linear JEPA with a learned linear predictor P and no stop-gradient, plus a coding-rate or squared VICReg-type regulariser. Claim: complete collapse (0, P0) is a local minimum iff kappa(P0) > mu*alpha/2 (or 2*lam). Large predictors always meet this. These minima are non-global. With P = I, collapse is local iff global.

Verdicts:
1. Sharp criterion: PARTLY_KNOWN. Drive vs Decay (2610.02344, Sec. 3.2, Thm A.2/A.3, Table 3) has the same drive-versus-decay mechanism, with the decay set by W_p^T W_p and doses for VICReg and SIGReg. Its setting is linearised stop-gradient/EMA dynamics, not a loss landscape. Ziyin et al. 2022 (2210.00638) give collapse-as-local-minimum thresholds for regularised linear SSL with no predictor. The proof is a short exercise.
2. Bound kappa(P) >= (1-||K||)(1+sigma_min(P)^2), so large predictors trap: PARTLY_KNOWN. Drive vs Decay states that a large predictor initialisation makes collapse stable (mu ~ 1/alpha). The bound itself is routine.
3. Collapsed minima are non-global (with the explicit scalar instance): NOT_FOUND as a stated theorem. Dual Perspectives (2507.01028) treats no-stop-gradient collapse as the global minimum under weight decay. Pokle et al. prove no predictor-case landscape theorem. Non-globality is a one-line rank-one computation.
4. Identity predictor, local iff global: PARTLY_KNOWN. It is a water-filling/convexity corollary and close in spirit to Ziyin et al.

Depth: everything here is elementary. Any value lies in packaging the result as a clean, global-in-W landscape statement for no-stop-gradient JEPA with anti-collapse regularisers. That is the counterpart of the known stop-gradient stability analysis (Drive vs Decay), not a new mechanism.

Limits: I could not read Drive vs Decay Appendix J, and I saw only the abstract of the ICLR 2026 early-collapse paper. I did not open C-JEPA, Littwin, MCR2/TCR or Halvagal in full. Fetches went through a summariser.
