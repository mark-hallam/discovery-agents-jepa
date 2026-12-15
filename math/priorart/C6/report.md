# C6 prior-art report: whitened SIGReg vs probe accuracy in the two-class Gaussian model

**Sources:** m36/R1.md and m74/R2.md. Both state the same closed form F and the same d^-4 constant. R1 also proves strict monotonicity and affine invariance. R2 adds a non-asymptotic bound.

## Verdicts

- **(A) Affine invariance: KNOWN.** This is the standard invariance of standardised BHEP-type statistics (Ebner and Henze 2020 review; Ebner et al. 2026 spectra paper). It is folklore.
- **(B) Closed form F and one-parameter reduction: PARTLY_KNOWN.** Ebner and Henze (Bahadur efficiencies, Thm 3.1) publish the population Epps-Pulley functional for any alternative. F is that functional evaluated for the symmetric mixture, so it is routine. KerJEPA Thm 7 gives the sliced-MMD form. No source found states this mixture formula.
- **(C) acc = Phi(a/sqrt(1-a^2)): KNOWN.** This is textbook LDA: the Bayes error is Phi(-Delta/2), and the change of variable uses Sherman-Morrison.
- **(D) Strict monotonicity / total rank reversal: PARTLY_KNOWN.**
  - Limits of SIGReg (abstract) reports, empirically, that a chance-level representation is chosen over a perfect one at identity covariance.
  - Radojicic, Nordhausen and Virta (EJS 2021, Lemma 1, eq. B.2) prove the kurtosis analogue: in this model the squared excess kurtosis of a projection is strictly increasing in the separation.
  - Strict monotonicity of the full EP functional was not found. It is a modest, genuine lemma (a single-crossing argument plus a tail bound), not a deep one.
- **(E) d^-4 law with constant 1.3679 a^8: PARTLY_KNOWN.**
  - Limits of SIGReg reports the qualitative shrinkage with dimension, without a rate.
  - Ramdas et al. 2015 show kernel-discrepancy decay in high dimension in a different setting.
  - The exact constant was not found. The derivation is routine: the fourth-cumulant leading term, a Gaussian 8th moment and sphere moments.

## Main gap

The full Limits of SIGReg paper could not be opened: OpenReview showed a browser check and no arXiv version was found. If it has a mixture formula, (B) and possibly (E) become KNOWN.

## Correction to the brief

arXiv 2611.31216 is not that paper. It is "LeJEPA Features Are Not Isotropic, and Should Not Be", which gives single-Gaussian closed forms only.

## Overall depth

Most of the cluster is folklore-level. The most defensible novelty is the strict monotonicity in (D), together with the clean quantitative d^-4 statement.
