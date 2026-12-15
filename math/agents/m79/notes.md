# Notes (m79, area F)

Choice. The seed asked for a collapse-of-the-unpredictable theorem and under which regulariser it holds. The anomaly I followed: SIGReg is bounded, while the price a single-point predictor pays for averaging futures grows linearly with embedding variance, so erasure should be all-or-nothing at a threshold. The assumption questioned: SIGReg always prevents collapse. Borrowed tools: Renyi maximal correlation and a pointwise characteristic-function inequality.

Path. The scalar Gaussian case gave the slope sqrt(2 pi) - sqrt(pi)/2 at collapse. The slope is universal, so I looked for a global inequality S(nu) >= S(delta_0) - tau Var(nu). A convexity proof worked only for centred laws; a pointwise argument in t works for all laws and windows, including the lab trapezoid rule. Maximal correlation extends the bound to every encoder, and a two-feature witness (a tiny auxiliary feature the predictor amplifies) makes the threshold sharp for d >= 2.

Dropped: whitened linear JEPA as CCA (known); slow feature analysis (known); two-mode predictor gap 1 - 2/pi (Lloyd-Max, known); winner-takes-all binarisation collapse and feature reversal (could not prove the general optimum); Cramer-decomposition incompatibility of bimodal noise with a Gaussian latent (probably in Klindt et al.); coding-rate water-filling threshold (too close to MCR2); non-normal shared encoder versus CCA (kept only as the witness); scalar shrinkage curve (no closed form); finite-batch sharp threshold (constant not sharp).

Caveats: population objective only; nothing about dynamics or the optimum above the threshold; novelty checked by a short web search only.
