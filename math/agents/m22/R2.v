(* MAIN: virial_cr_derive virial_cr_stationary_iff virial_cr_pred_bound virial_cr_water_level virial_cr_loss_value psi_derive virial_mo_derive virial_mo_stationary_iff virial_mo_variance_le_one virial_mo_level virial_mo_loss_value *)
(* R2: the output-scaling (virial) identity, embedding dimension d = 1, fully formal.
   An encoder with scalar output z is rescaled to (1+t) z.  Then
     e = E (z - z')^2  becomes (1+t)^2 e,    k = Var z  becomes (1+t)^2 k.
   Coding-rate loss   Lcr(t) = (1+t)^2 e - (mu/2) ln (1 + alpha (1+t)^2 k)
   Moments-only loss  Lmo(t) = (1+t)^2 e + nu ((1+t)^2 k - 1)^2            *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

(* derivative of the coding-rate loss along the output-scaling direction, at t = 0 *)
Theorem virial_cr_derive (e k mu alpha : R) :
  0 <= k -> 0 < alpha ->
  is_derive (fun t => (1 + t) * (1 + t) * e - mu / 2 * ln (1 + alpha * ((1 + t) * (1 + t) * k)))
            0 (2 * e - mu * alpha * k / (1 + alpha * k)).
Proof.
  intros Hk Ha.
  assert (Hak : 0 <= alpha * k) by nra.
  auto_derive.
  - replace ((1 + 0) * (1 + 0) * k) with k by ring. lra.
  - replace ((1 + 0) * (1 + 0) * k) with k by ring. field. lra.
Qed.

(* stationarity <-> the error/variance identity e = (mu/2) alpha k / (1 + alpha k) *)
Theorem virial_cr_stationary_iff (e k mu alpha : R) :
  0 <= k -> 0 < alpha ->
  (2 * e - mu * alpha * k / (1 + alpha * k) = 0 <-> e = mu / 2 * (alpha * k / (1 + alpha * k))).
Proof.
  intros Hk Ha. assert (Hak : 0 <= alpha * k) by nra.
  split; intros H.
  - replace (mu / 2 * (alpha * k / (1 + alpha * k))) with (mu * alpha * k / (1 + alpha * k) / 2)
      by (field; lra). lra.
  - rewrite H. field. lra.
Qed.

(* at a stationary point the prediction error is strictly below mu/2 *)
Theorem virial_cr_pred_bound (e k mu alpha : R) :
  0 <= k -> 0 < alpha -> 0 < mu ->
  e = mu / 2 * (alpha * k / (1 + alpha * k)) -> e < mu / 2.
Proof.
  intros Hk Ha Hmu ->.
  assert (Hak : 0 <= alpha * k) by nra.
  assert (alpha * k / (1 + alpha * k) < 1).
  { apply Rmult_lt_reg_r with (1 + alpha * k); [lra|].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l; lra. }
  nra.
Qed.

(* exchangeable views: e = 2 k (1 - r) with r the view-to-view correlation.  If the mode is
   active (k > 0) then r > 1 - mu*alpha/4, r < 1, and k sits at the water level. *)
Theorem virial_cr_water_level (k r mu alpha : R) :
  0 < k -> 0 < alpha -> 0 < mu ->
  2 * k * (1 - r) = mu / 2 * (alpha * k / (1 + alpha * k)) ->
  1 - mu * alpha / 4 < r /\ r < 1 /\ k = mu / (4 * (1 - r)) - 1 / alpha.
Proof.
  intros Hk Ha Hmu H.
  assert (Hak : 0 < alpha * k) by nra.
  assert (H1 : 0 < 1 + alpha * k) by lra.
  assert (H2 : 4 * (1 - r) * (1 + alpha * k) = mu * alpha).
  { assert (E : mu / 2 * (alpha * k / (1 + alpha * k)) * (1 + alpha * k) = mu / 2 * (alpha * k))
      by (field; lra).
    rewrite <- H in E.
    assert (k * (4 * (1 - r) * (1 + alpha * k)) = k * (mu * alpha)) by lra.
    apply Rmult_eq_reg_l in H0; lra. }
  assert (Hr1 : r < 1).
  { destruct (Rlt_or_le r 1) as [|Hge]; [assumption|].
    assert (4 * (1 - r) * (1 + alpha * k) <= 0) by nra. nra. }
  split; [nra|]. split; [assumption|].
  assert (Hk' : 1 + alpha * k = mu * alpha / (4 * (1 - r))).
  { apply Rmult_eq_reg_l with (4 * (1 - r)); [|lra].
    replace (4 * (1 - r) * (mu * alpha / (4 * (1 - r)))) with (mu * alpha) by (field; lra). lra. }
  assert (k = (mu * alpha / (4 * (1 - r)) - 1) / alpha).
  { rewrite <- Hk'. field. lra. }
  rewrite H0. field. split; lra.
Qed.

(* total loss at a stationary point is a function of the variance alone *)
Theorem virial_cr_loss_value (e k mu alpha : R) :
  e = mu / 2 * (alpha * k / (1 + alpha * k)) ->
  e - mu / 2 * ln (1 + alpha * k)
  = mu / 2 * (alpha * k / (1 + alpha * k) - ln (1 + alpha * k)).
Proof. intros ->. ring. Qed.

(* psi(k) = (mu/2) (alpha k/(1+alpha k) - ln(1+alpha k)) has derivative
   -(mu/2) alpha^2 k/(1+alpha k)^2  (negative for k > 0, mu > 0) *)
Theorem psi_derive (k mu alpha : R) :
  0 <= k -> 0 < alpha ->
  is_derive (fun x => mu / 2 * (alpha * x / (1 + alpha * x) - ln (1 + alpha * x)))
            k (- (mu / 2) * (alpha * alpha * k) / ((1 + alpha * k) * (1 + alpha * k))).
Proof.
  intros Hk Ha. assert (Hak : 0 <= alpha * k) by nra.
  auto_derive.
  - split; [lra|]. split; [lra|exact I].
  - field. lra.
Qed.

(* ---------------- moments-only regulariser nu (k - 1)^2 ---------------- *)

Theorem virial_mo_derive (e k nu : R) :
  is_derive (fun t => (1 + t) * (1 + t) * e
                      + nu * (((1 + t) * (1 + t) * k - 1) * ((1 + t) * (1 + t) * k - 1)))
            0 (2 * e - 4 * nu * k * (1 - k)).
Proof. auto_derive; [exact I|ring]. Qed.

Theorem virial_mo_stationary_iff (e k nu : R) :
  (2 * e - 4 * nu * k * (1 - k) = 0 <-> e = 2 * nu * k * (1 - k)).
Proof. split; intros H; lra. Qed.

(* since e >= 0, an active mode never exceeds the variance target 1 *)
Theorem virial_mo_variance_le_one (e k nu : R) :
  0 <= e -> 0 < k -> 0 < nu -> e = 2 * nu * k * (1 - k) -> k <= 1.
Proof.
  intros He Hk Hnu H.
  destruct (Rle_or_lt k 1) as [|Hgt]; [assumption|].
  assert (0 < nu * k) by nra.
  assert (2 * (nu * k) * (1 - k) < 0) by nra. nra.
Qed.

(* exchangeable views, e = 2 k (1 - r): active modes sit at k = 1 - (1 - r)/nu, so r > 1 - nu *)
Theorem virial_mo_level (k r nu : R) :
  0 < k -> 0 < nu -> 2 * k * (1 - r) = 2 * nu * k * (1 - k) ->
  k = 1 - (1 - r) / nu /\ 1 - nu < r.
Proof.
  intros Hk Hnu H.
  assert (H1 : 1 - r = nu * (1 - k)).
  { apply Rmult_eq_reg_l with (2 * k); [|lra]. lra. }
  split.
  - rewrite H1. field. lra.
  - nra.
Qed.

Theorem virial_mo_loss_value (e k nu : R) :
  e = 2 * nu * k * (1 - k) -> e + nu * ((k - 1) * (k - 1)) = nu * (1 - k * k).
Proof. intros ->. ring. Qed.
