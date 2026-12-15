# m63 notes

Target: one law behind collapse and under-used dimensions. Mechanism: in kernel form, S(Q) = sqrt(2 pi) E exp(-(y-y')^2/2) - 2 sqrt(pi) E exp(-y^2/4) + const, and slicing turns embedding variance into a SIGReg gain of at most c0/d per unit, c0 = sqrt(2 pi)(1 - 2^(-3/2)). Assumption questioned: that the count of unstable modes at collapse gives the learned rank.

R1: the tangent inequality S >= S0 - c0 Var holds for every centred law (Jensen on the kernel form), which makes the collapse threshold global and distribution-free: lam* = d mu/(d mu + c0).

R2: for Gaussian data the same slope bound gives an exact drop rule, a strict shielding inequality, and a proved d = 2 counterexample: two modes unstable at collapse, global optimum of rank one.

Dropped:
- value and supremum of SIGReg at collapse alone (too easy);
- SIGReg as sliced MMD (known, KerJEPA);
- Gaussian-only local threshold (too close to Drive vs. Decay);
- non-centred or bias version (could not prove);
- distribution-free drop rule with sharp constant (could not prove);
- symmetry breaking in the isotropic case (false near threshold);
- closed form for the true d = 2 competition threshold 0.3284 (numerical only);
- sharp nonlinear-predictor threshold (sharpness fails);
- soft compactness version of the counterexample (replaced by explicit bounds);
- truncated or finite-sample versions (not attempted).

Prior-art check: web search plus automated summaries of Drive vs. Decay and the ICML 2026 BHEP paper.
