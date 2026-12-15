# b223 r1 notes

Law: the probe standardises each of the 16 dims to unit weight, and with whitened z the prediction loss is sum_i (1 - rho_i^2) (a nonlinear CCA between views). So any dim whose inter-view correlation rho_i is low is forced to unit variance by SIGReg and then given full weight by the probe: this explains both under-used dimensions and the loss to PCA. Prediction: raise rho per dim, or stop forcing isotropy.

- c1: predict the leave-one-out centroid of K=4 views; target noise variance falls by 1/(K-1).
- c2: encode as the marginal E_view[enc(view)] over 9 shifts x 8 masks (72 views), removing view nuisance and the clean-input train/test mismatch.
- c3: replace SIGReg with coding rate (rate-distortion): variance_i = mu/(2(1-rho_i^2)) - eps^2, floor 0.25, no Gaussian shape constraint.

All three also vectorise view generation (per-sample shifts) and use a time-based cosine schedule with no 1500-step cap.

Thrown away: Wiener shrinkage fitted in closed form (rule 2 risk); encoding with predictor output (scale undone by standardiser); conv encoder (ordinary); shift-conditioned predictor; VICReg covariance term (subsumed by coding rate); EMA target (does not address the law).

Nothing was scored; only the smoke test was run.
