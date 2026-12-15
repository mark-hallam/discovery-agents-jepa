# Prior art report, cluster C1

Floor and minimiser of population SIGReg on a k-dimensional subspace (m17, m42, m08: one result, three write-ups).

## Verdicts

1. Pythagoras decomposition and positive floor: PARTLY_KNOWN. Short exercise.
2. Closed forms (psi* as a Tricomi ratio, S*(k,d)): NOT_FOUND. Routine computation.
3. Minimiser exists and is a Gaussian scale mixture via self-decomposability; atom 2^-(d-k)/2: NOT_FOUND. The real content.
4. Minimiser not Gaussian; every Gaussian on V strictly above the floor: NOT_FOUND. Exercise given 2.
5. Covariance (d-3)/(k-3) > d/k; infinite variance for k <= 3: NOT_FOUND. Two-line moment computation.
6. Affine extension (m17 only): NOT_FOUND. Trivial remark.

## Nearest sources (all opened)

- KerJEPA (arXiv 2512.19605), Theorem 7: SIGReg is an MMD with an explicit kernel. Sub-claim 1 is the projection argument this view implies; KerJEPA does not carry it out.
- Das and Chaudhari, "LeJEPA Features Are Not Isotropic, and Should Not Be" (arXiv 2611.31216): closest paper. Prop. B.1 expands SIGReg to second order on a rank-r Gaussian at variance d/r; Sec. 2.1 finds low-rank minimisers numerically only. No exact floor, minimiser or optimal variance.
- Bosch and Simon (arXiv 1405.4176): inverse Beta laws are self-decomposable. The tool behind sub-claim 3; the SIGReg use is absent.
- LocaLeJEPA, UR-JEPA, Beyond Gaussian Worlds, VISReg, Weak-SIGReg, Baringhaus-Ebner-Henze 2017: no overlap.

## Assessment

No source states the result. It is one coherent theorem, elementary apart from one cited classical fact. Sub-claim 3 is a genuine observation; the rest is careful calculation. The constant (d-3)/(k-3) and the k <= 3 threshold were not found anywhere and are easy to test.

## Limits

"Limits of SIGReg" (NeurIPS 2026): abstract only, full text not found. LeJEPA and KerJEPA appendices partly unread. Bondesson and Ismail-Kelker not opened. Proofs not re-verified. NOT_FOUND is not a priority claim.
