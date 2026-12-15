# C4 prior-art report: expected finite-batch SIGReg and batch-size-1 collapse (m29/R2)

**(a) Closed form and expected batch statistic: KNOWN.** LeJEPA (arXiv 2511.08544) Theorem 6 states E[L_hat] = L + (1/N) int w(t)(1 - |phi|^2) dt, which is our T_N = N S + sqrt(2 pi)(1 - E e^{-V^2/2}) after multiplying by N. Shared Gaussianization (arXiv 2610.10299) Prop. 4 restates it. The Gaussian-kernel double sum is the classical BHEP form (Baringhaus, Ebner, Henze 2017).

**(b) Batch size 1, collapse is the unique minimiser: PARTLY_KNOWN.** Not stated anywhere I found, but it is a two-line corollary of Theorem 6. Shared Gaussianization already shows the plug-in bias rewards concentration for B >= 2. Trivial depth; useful only as a counterexample to "SIGReg has no point-mass minimum" (said informally in LeJEPA and UR-JEPA).

**(c) Global tangent bound with sharp c_N = N c_P - sqrt(2 pi): NOT_FOUND.** No source has the constant or the inequality. The slope is a routine derivative of published formulas; the global bound is a short, neat exercise. Not a priority claim.

**(d) Collapse threshold lam <= d mu_1/(c_N + d mu_1): PARTLY_KNOWN.** Shared Gaussianization Prop. 6 and Sec. 6.3 give lam_c = 1/(1 + B g_S) and say LeJEPA's critical SIGReg weight decreases with batch size, with experiments at B = 64, 256, 1024. That is the same law for a nuisance transition, local, with no explicit constant. Drive vs. Decay has a linearised collapse-escape condition with a SIGReg dose. Ours adds the explicit constant, the collapse channel and global = local.

**Overall.** The cluster is mostly an explicit-constant refinement of results published in Oct to Nov 2026. The one checkable new item is the numeric collapse prediction from c_N.

**Limits.** Fetch tool summarises pages; appendices of several papers and the classical originals were not read; OpenReview blocked.
