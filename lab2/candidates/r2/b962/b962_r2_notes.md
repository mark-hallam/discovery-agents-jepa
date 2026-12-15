# b962 round 2 notes

Law: the verifier standardises each axis before a C=1 logistic probe, so per-axis spectrum is irrelevant; what matters is the share of (unit) variance that is between-class rather than within-class (Fisher ratio, tr Sb / tr St). Collapse and dimension under-use are both failures of this one ratio. Within-class scatter has three sources: view noise, off-distribution readout (clean images never trained on), and lack of clustering pressure.

- c1 attacks off-distribution readout: b336 whitening + Sinkhorn codes, with clean targets (my r1 c1) predicted from two variably masked contexts.
- c2 attacks clustering directly: with Cov=I fixed, minimise tr(Sw) via balanced cluster-conditional-mean targets. K=20 because rank(Sb) <= K-1 must reach 16 dims; any finer pools less.
- c3 attacks view noise at readout: encode = mean of encoder over 9 shifts x 8 fixed masks = E[z|image], the quantity the JEPA target estimates.

Discarded: rescaling dims by canonical correlation (undone by StandardScaler); predictor-output readout (off-distribution on clean inputs); larger encoder (time-bound); Reynolds-averaged training (scored 0.70 in r1); more Rao-Blackwellised training targets (0.74 in r1).
