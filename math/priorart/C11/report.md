# C11 prior-art report: innovation trade-off, delay line

**(A) Loss reduction d - ||W K W^T||_F^2: KNOWN.** This is a special case of Theorem 2.1 of arXiv 2611.35007 (predictor eliminated for a linear encoder without stop-gradient; set the covariances to I). It is also Tang et al. 2023's trace objective (Theorem 6). Routine.

**(B) d = 1 optimum 1 - rho(S)^2, symmetric part only: PARTLY_KNOWN.** It follows in one line from w^T K w = w^T S w and the Rayleigh quotient. It is the MAF/TICA eigenproblem with |q| in place of q. Tang et al. Section 5 already notes that one shared representation cannot follow the distinct left and right singular vectors of non-symmetric dynamics. Folklore-level.

**(C1) Delay line, sin^2(pi/(n+1)) and four minimisers: PARTLY_KNOWN.** It is 1 minus the squared numerical radius of the Jordan block, cos(pi/(n+1)) (Haagerup and de la Harpe 1992, stated in arXiv 1202.3963, Eq. 1.1). Equivalently it is the maximum lag-1 autocorrelation of MA(n-1), from Davies, Pate and Frost 1974. I recall that but did not verify it in an opened source.

**(C2, C3) Optimum keeps the pure-noise coordinate; erasing it costs sin^2(pi/n) - sin^2(pi/(n+1)): NOT_FOUND.** No JEPA, self-predictive RL or TICA/VAMP source I opened states this counterexample or these closed forms. The JEPA papers I opened, 2511.09783 and 2611.35007, suggest the opposite (unpredictable directions are dropped), but they impose no whitening constraint. Mathematically it is (B) applied to Jordan blocks of size n and n-1, an exercise. Its value is a clean counterexample to "JEPA discards the unpredictable".

**(C4) Separate encoders give loss 0: KNOWN.** Trivial instance of the left/right (SVD, VAMP) picture, as in Tang et al. Theorem 11.

Limits: the Davies, Pate and Frost text was not reachable. I did not open VJEPA, VAMP, Littwin et al. or the SFA papers.
