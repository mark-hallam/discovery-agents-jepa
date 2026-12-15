(* MAIN: sigreg_pointwise_core sigreg_pointwise_strict sigreg_bookkeeping collapse_threshold_assembly *)
(* R1 (agent m51): deterministic core of the collapse dichotomy for linear LeJEPA with
   population SIGReg.  What is proved here, and what is left to the written proof, is listed
   under FORMALISED in R1.md.

   Notation of R1.md:  h(x) = exp(-x) - 1 + x,  Y, Y' i.i.d. centred,  D = Y - Y'.
   sigreg_pointwise_core is the pointwise (integrand-level) inequality whose expectation over
   (y, c) = (Y, Y') is Lemma 2:  E h(D^2/2) - sqrt2 * E h(Y^2/4) >= (2 - sqrt2) * E h(Y^2/4);
   the term c*y*(1 - exp(-y^2/2)) is the supporting-line (Jensen) term, whose expectation is
   E[Y'] * E[Y (1 - exp(-Y^2/2))] = 0. *)
From Coq Require Import Reals Lra Psatz.
Local Open Scope R_scope.

Definition h (x : R) : R := exp (- x) - 1 + x.

Lemma exp_ge_1_plus (w : R) : 1 + w <= exp w.
Proof.
  destruct (Req_dec w 0) as [->|Hw].
  - rewrite exp_0. lra.
  - left. apply exp_ineq1. exact Hw.
Qed.

Lemma h_nonneg (x : R) : 0 <= h x.
Proof. unfold h. pose proof (exp_ge_1_plus (- x)). lra. Qed.

Lemma h_pos (x : R) : x <> 0 -> 0 < h x.
Proof.
  intros Hx. unfold h.
  assert (H : 1 + - x < exp (- x)) by (apply exp_ineq1; lra).
  lra.
Qed.

(* h(2x) - 2 h(x) = (1 - exp(-x))^2 *)
Lemma h_double (x : R) : h (2 * x) = 2 * h x + (1 - exp (- x)) * (1 - exp (- x)).
Proof.
  unfold h.
  replace (- (2 * x)) with (- x + - x) by ring.
  rewrite exp_plus. ring.
Qed.

Lemma sqrt2_bounds : 1 < sqrt 2 < 2.
Proof.
  split.
  - rewrite <- sqrt_1 at 1. apply sqrt_lt_1; lra.
  - replace 2 with (sqrt 4) at 2.
    + apply sqrt_lt_1; lra.
    + replace 4 with (2 * 2) by ring. apply sqrt_square. lra.
Qed.

(* Supporting-line step: g(y - c) + c * g'(y) >= g(y) with g(x) = h(x^2/2). *)
Lemma jensen_pointwise (y c : R) :
  h (y * y / 2) <= h ((y - c) * (y - c) / 2) + c * y * (1 - exp (- (y * y / 2))).
Proof.
  unfold h.
  set (E := exp (- (y * y / 2))).
  assert (HE0 : 0 < E) by apply exp_pos.
  assert (HE1 : E <= 1).
  { unfold E. rewrite <- exp_0.
    destruct (Req_dec (y * y / 2) 0) as [->|Hn].
    - rewrite Ropp_0. lra.
    - left. apply exp_increasing. pose proof (Rle_0_sqr y) as Hs. unfold Rsqr in Hs. lra. }
  assert (Hsplit : exp (- ((y - c) * (y - c) / 2)) = E * exp (c * y - c * c / 2)).
  { unfold E. rewrite <- exp_plus. f_equal. field. }
  rewrite Hsplit.
  pose proof (exp_ge_1_plus (c * y - c * c / 2)) as Hw.
  assert (Hm : E * (1 + (c * y - c * c / 2)) <= E * exp (c * y - c * c / 2)).
  { apply Rmult_le_compat_l; lra. }
  assert (Hc : 0 <= c * c * (1 - E)).
  { apply Rmult_le_pos; [pose proof (Rle_0_sqr c) as Hs; unfold Rsqr in Hs; lra | lra]. }
  nra.
Qed.

Theorem sigreg_pointwise_core (y c : R) :
  (2 - sqrt 2) * h (y * y / 4)
  <= h ((y - c) * (y - c) / 2) + c * y * (1 - exp (- (y * y / 2)))
     - sqrt 2 * h (y * y / 4).
Proof.
  pose proof (jensen_pointwise y c) as HJ.
  pose proof (h_double (y * y / 4)) as HD.
  replace (2 * (y * y / 4)) with (y * y / 2) in HD by field.
  pose proof (Rle_0_sqr (1 - exp (- (y * y / 4)))) as Hs. unfold Rsqr in Hs.
  lra.
Qed.

Theorem sigreg_pointwise_strict (y : R) :
  y <> 0 -> 0 < (2 - sqrt 2) * h (y * y / 4).
Proof.
  intros Hy.
  apply Rmult_lt_0_compat.
  - pose proof sqrt2_bounds. lra.
  - apply h_pos. intros H0.
    assert (Hyy : y * y = 0) by lra.
    apply Rmult_integral in Hyy. tauto.
Qed.

(* Bookkeeping: with EK = E exp(-D^2/2), EG = E exp(-Y^2/4), v = E Y^2 = E D^2 / 2, the kernel
   form of S minus the claimed lower bound s0 - kappa * v equals sqrt(2 pi) times
   (E h(D^2/2) - sqrt2 * E h(Y^2/4)). *)
Theorem sigreg_bookkeeping (EK EG v : R) :
  let s0 := sqrt (2 * PI) * (1 - sqrt 2 + / sqrt 3) in
  let kappa := sqrt (2 * PI) * (1 - / (2 * sqrt 2)) in
  (sqrt (2 * PI) * EK - 2 * sqrt PI * EG + sqrt (2 * PI) * / sqrt 3) - (s0 - kappa * v)
  = sqrt (2 * PI) * ((EK - 1 + v) - sqrt 2 * (EG - 1 + v / 4)).
Proof.
  intros s0 kappa. unfold s0, kappa.
  assert (H2 : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  assert (Hs2 : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (HP : sqrt (2 * PI) = sqrt 2 * sqrt PI).
  { apply sqrt_mult; [lra | left; apply PI_RGT_0]. }
  rewrite HP.
  set (s := sqrt 2) in *. set (p := sqrt PI). set (r := / sqrt 3).
  assert (Hinv : / (2 * s) = s / 4).
  { apply Rmult_eq_reg_l with (2 * s); [ | lra ].
    rewrite Rinv_r by lra. lra. }
  rewrite Hinv.
  assert (Hk : p * EG * (s * s) = p * EG * 2) by (rewrite H2; ring).
  assert (Hv : p * v * (s * s) = p * v * 2) by (rewrite H2; ring).
  assert (H1 : p * (s * s) = p * 2) by (rewrite H2; ring).
  ring_simplify. ring_simplify in Hk. ring_simplify in Hv. ring_simplify in H1.
  lra.
Qed.

(* Final assembly of part (a): T = tr(W Sigma W^T) >= 0, Lp = tr(W Delta W^T) >= mu * T,
   Sg = E_u S_W(u) >= s0 - kappa * T / d, and a * mu >= b * kappa / d give L(W) >= L(0) = b * s0,
   strictly if the SIGReg bound is strict (which it is for W <> 0). *)
Theorem collapse_threshold_assembly (a b d kappa mu s0 T Lp Sg : R) :
  0 < a -> 0 < b -> 0 < d -> 0 <= T ->
  mu * T <= Lp ->
  b * kappa / d <= a * mu ->
  (s0 - kappa * T / d <= Sg -> b * s0 <= a * Lp + b * Sg) /\
  (s0 - kappa * T / d < Sg -> b * s0 < a * Lp + b * Sg).
Proof.
  intros Ha Hb Hd HT HLp Hthr.
  assert (H1 : a * (mu * T) <= a * Lp) by (apply Rmult_le_compat_l; lra).
  assert (H2 : (b * kappa / d) * T <= (a * mu) * T) by (apply Rmult_le_compat_r; lra).
  assert (H3 : b * (kappa * T / d) = (b * kappa / d) * T) by (field; lra).
  split; intros HS.
  - assert (H4 : b * (s0 - kappa * T / d) <= b * Sg) by (apply Rmult_le_compat_l; lra). lra.
  - assert (H4 : b * (s0 - kappa * T / d) < b * Sg) by (apply Rmult_lt_compat_l; lra). lra.
Qed.
