(* MAIN: mode_min_global mode_min_unique mode_value_closed_form mode_value_inactive value_monotone_in_cost diagonal_problem_lower_bound two_mode_rearrangement predictor_cost_le rank_predictor_ge rotation_d1_pred_loss rotation_d1_lower_bound rotation_quarter_turn_collapse *)
(* Deterministic core of R1: linear JEPA + coding-rate regulariser.
   After whitening and diagonalisation (written proof), the objective is a sum of
   one-mode functions phi c mu alpha t = c*t - (mu/2) ln(1+alpha t), t >= 0. *)
From Coq Require Import Reals Lra Psatz.
Local Open Scope R_scope.

Definition phi (c mu alpha t : R) : R := c * t - mu / 2 * ln (1 + alpha * t).
Definition tstar (c mu alpha : R) : R := Rmax 0 (mu / (2 * c) - 1 / alpha).

Lemma ln_div (x y : R) : 0 < x -> 0 < y -> ln (x / y) = ln x - ln y.
Proof.
  intros Hx Hy. unfold Rdiv.
  rewrite ln_mult; [|exact Hx|apply Rinv_0_lt_compat; exact Hy].
  rewrite ln_Rinv by exact Hy. ring.
Qed.

Lemma ln_le_sub1 (y : R) : 0 < y -> ln y <= y - 1.
Proof.
  intros Hy.
  destruct (Rle_or_lt (ln y) (y - 1)) as [H|H]; [exact H|].
  exfalso.
  pose proof (exp_ineq1_le (y - 1)) as H1.
  pose proof (exp_increasing _ _ H) as H2.
  rewrite (exp_ln y Hy) in H2. lra.
Qed.

Lemma ln_lt_sub1 (y : R) : 0 < y -> y <> 1 -> ln y < y - 1.
Proof.
  intros Hy Hne.
  destruct (Rlt_or_le (ln y) (y - 1)) as [H|H]; [exact H|].
  exfalso.
  assert (Hne' : y - 1 <> 0) by lra.
  pose proof (exp_ineq1 (y - 1) Hne') as H1.
  destruct H as [H|H].
  - pose proof (exp_increasing _ _ H) as H2. rewrite (exp_ln y Hy) in H2. lra.
  - assert (Hexp : exp (y - 1) = y) by (rewrite H; apply exp_ln; exact Hy). lra.
Qed.

(* phi t - phi s in terms of the ratio (1+alpha t)/(1+alpha s) *)
Lemma phi_diff (c mu alpha s t : R) :
  0 < alpha -> 0 <= s -> 0 <= t ->
  phi c mu alpha t - phi c mu alpha s =
  c * (t - s) - mu / 2 * ln ((1 + alpha * t) / (1 + alpha * s)).
Proof.
  intros Ha Hs Ht. unfold phi.
  assert (H1 : 0 < 1 + alpha * t) by nra.
  assert (H2 : 0 < 1 + alpha * s) by nra.
  rewrite (ln_div _ _ H1 H2). ring.
Qed.

Lemma tstar_nonneg (c mu alpha : R) : 0 <= tstar c mu alpha.
Proof. unfold tstar. apply Rmax_l. Qed.

(* Slope identity at tstar: either tstar > 0 and the first-order condition holds,
   or tstar = 0 and the slope at 0 is nonnegative. *)
Lemma tstar_cases (c mu alpha : R) :
  0 < c -> 0 < mu -> 0 < alpha ->
  (c < mu * alpha / 2 /\ tstar c mu alpha = mu / (2 * c) - 1 / alpha
     /\ 1 + alpha * tstar c mu alpha = mu * alpha / (2 * c)) \/
  (mu * alpha / 2 <= c /\ tstar c mu alpha = 0).
Proof.
  intros Hc Hmu Ha. unfold tstar.
  destruct (Rlt_or_le c (mu * alpha / 2)) as [H|H].
  - left. split; [exact H|].
    assert (Hpos : 0 < mu / (2 * c) - 1 / alpha).
    { assert (E : mu / (2 * c) - 1 / alpha = (mu * alpha / 2 - c) / (c * alpha))
        by (field; lra).
      rewrite E. apply Rdiv_lt_0_compat; nra. }
    rewrite Rmax_right by lra. split; [reflexivity|]. field. lra.
  - right. split; [exact H|].
    assert (Hneg : mu / (2 * c) - 1 / alpha <= 0).
    { assert (E : mu / (2 * c) - 1 / alpha = - ((c - mu * alpha / 2) / (c * alpha)))
        by (field; lra).
      rewrite E.
      assert (0 <= (c - mu * alpha / 2) / (c * alpha)).
      { apply Rmult_le_pos; [lra|]. apply Rlt_le, Rinv_0_lt_compat. nra. }
      lra. }
    rewrite Rmax_left by lra. reflexivity.
Qed.

(* (1) tstar is a global minimiser of the one-mode objective on t >= 0. *)
Theorem mode_min_global (c mu alpha t : R) :
  0 < c -> 0 < mu -> 0 < alpha -> 0 <= t ->
  phi c mu alpha (tstar c mu alpha) <= phi c mu alpha t.
Proof.
  intros Hc Hmu Ha Ht.
  pose proof (tstar_nonneg c mu alpha) as Hs.
  pose proof (phi_diff c mu alpha (tstar c mu alpha) t Ha Hs Ht) as Hd.
  set (s := tstar c mu alpha) in *.
  assert (Hden : 0 < 1 + alpha * s) by nra.
  assert (Hnum : 0 < 1 + alpha * t) by nra.
  assert (Hy : 0 < (1 + alpha * t) / (1 + alpha * s)) by (apply Rdiv_lt_0_compat; lra).
  pose proof (ln_le_sub1 _ Hy) as Hln.
  assert (E : (1 + alpha * t) / (1 + alpha * s) - 1 = alpha * (t - s) / (1 + alpha * s))
    by (field; lra).
  rewrite E in Hln.
  destruct (tstar_cases c mu alpha Hc Hmu Ha) as [[Hact [_ H1]]|[Hin H0]]; fold s in H1 || fold s in H0.
  - assert (E2 : mu / 2 * (alpha * (t - s) / (1 + alpha * s)) = c * (t - s)).
    { rewrite H1. field. split; lra. }
    assert (mu / 2 * ln ((1 + alpha * t) / (1 + alpha * s)) <= c * (t - s)).
    { rewrite <- E2. apply Rmult_le_compat_l; lra. }
    lra.
  - rewrite H0 in *.
    assert (E2 : alpha * (t - 0) / (1 + alpha * 0) = alpha * t) by (field; lra).
    rewrite E2 in Hln.
    assert (mu / 2 * ln ((1 + alpha * t) / (1 + alpha * 0)) <= mu / 2 * (alpha * t)).
    { apply Rmult_le_compat_l; lra. }
    nra.
Qed.

(* (2) and it is the unique one. *)
Theorem mode_min_unique (c mu alpha t : R) :
  0 < c -> 0 < mu -> 0 < alpha -> 0 <= t -> t <> tstar c mu alpha ->
  phi c mu alpha (tstar c mu alpha) < phi c mu alpha t.
Proof.
  intros Hc Hmu Ha Ht Hne.
  pose proof (tstar_nonneg c mu alpha) as Hs.
  pose proof (phi_diff c mu alpha (tstar c mu alpha) t Ha Hs Ht) as Hd.
  set (s := tstar c mu alpha) in *.
  assert (Hden : 0 < 1 + alpha * s) by nra.
  assert (Hnum : 0 < 1 + alpha * t) by nra.
  assert (Hy : 0 < (1 + alpha * t) / (1 + alpha * s)) by (apply Rdiv_lt_0_compat; lra).
  assert (E : (1 + alpha * t) / (1 + alpha * s) - 1 = alpha * (t - s) / (1 + alpha * s))
    by (field; lra).
  assert (Hy1 : (1 + alpha * t) / (1 + alpha * s) <> 1).
  { intro Heq. rewrite Heq in E.
    assert (Hz : alpha * (t - s) / (1 + alpha * s) * (1 + alpha * s) = alpha * (t - s))
      by (field; lra).
    rewrite <- E in Hz. nra. }
  pose proof (ln_lt_sub1 _ Hy Hy1) as Hln.
  rewrite E in Hln.
  destruct (tstar_cases c mu alpha Hc Hmu Ha) as [[Hact [_ H1]]|[Hin H0]]; fold s in H1 || fold s in H0.
  - assert (E2 : mu / 2 * (alpha * (t - s) / (1 + alpha * s)) = c * (t - s)).
    { rewrite H1. field. split; lra. }
    assert (mu / 2 * ln ((1 + alpha * t) / (1 + alpha * s)) < c * (t - s)).
    { rewrite <- E2. apply Rmult_lt_compat_l; lra. }
    lra.
  - rewrite H0 in *.
    assert (E2 : alpha * (t - 0) / (1 + alpha * 0) = alpha * t) by (field; lra).
    rewrite E2 in Hln.
    assert (mu / 2 * ln ((1 + alpha * t) / (1 + alpha * 0)) < mu / 2 * (alpha * t)).
    { apply Rmult_lt_compat_l; lra. }
    nra.
Qed.

(* (3) closed form of the optimal one-mode value h(c) for an active mode. *)
Theorem mode_value_closed_form (c mu alpha : R) :
  0 < c -> 0 < mu -> 0 < alpha -> c < mu * alpha / 2 ->
  phi c mu alpha (tstar c mu alpha) =
  mu / 2 - c / alpha - mu / 2 * ln (mu * alpha / (2 * c)).
Proof.
  intros Hc Hmu Ha Hact.
  destruct (tstar_cases c mu alpha Hc Hmu Ha) as [[_ [H0 H1]]|[Hin _]]; [|lra].
  unfold phi. rewrite H1. rewrite H0. field. split; lra.
Qed.

Theorem mode_value_inactive (c mu alpha : R) :
  0 < c -> 0 < mu -> 0 < alpha -> mu * alpha / 2 <= c ->
  tstar c mu alpha = 0 /\ phi c mu alpha (tstar c mu alpha) = 0.
Proof.
  intros Hc Hmu Ha Hin.
  destruct (tstar_cases c mu alpha Hc Hmu Ha) as [[Hact _]|[_ H0]]; [lra|].
  split; [exact H0|]. rewrite H0. unfold phi.
  replace (1 + alpha * 0) with 1 by ring. rewrite ln_1. ring.
Qed.

(* (4) the optimal one-mode value is nonpositive and nonincreasing in the cost c:
   cheaper (more predictable) modes are always preferred. *)
Theorem value_monotone_in_cost (c1 c2 mu alpha : R) :
  0 < c1 -> c1 <= c2 -> 0 < mu -> 0 < alpha ->
  phi c1 mu alpha (tstar c1 mu alpha) <= phi c2 mu alpha (tstar c2 mu alpha)
  /\ phi c2 mu alpha (tstar c2 mu alpha) <= 0.
Proof.
  intros Hc1 Hle Hmu Ha.
  assert (Hc2 : 0 < c2) by lra.
  pose proof (tstar_nonneg c2 mu alpha) as Hs2.
  split.
  - apply Rle_trans with (phi c1 mu alpha (tstar c2 mu alpha)).
    + apply mode_min_global; assumption.
    + unfold phi. nra.
  - apply Rle_trans with (phi c2 mu alpha 0).
    + apply mode_min_global; lra.
    + unfold phi. replace (1 + alpha * 0) with 1 by ring. rewrite ln_1. lra.
Qed.

(* (5) the diagonalised m-mode problem: sum of one-mode objectives is bounded below
   by the sum of the one-mode optimal values. *)
Fixpoint sumn (m : nat) (f : nat -> R) : R :=
  match m with O => 0 | S k => sumn k f + f k end.

Theorem diagonal_problem_lower_bound (m : nat) (c t : nat -> R) (mu alpha : R) :
  0 < mu -> 0 < alpha ->
  (forall i, 0 < c i) -> (forall i, 0 <= t i) ->
  sumn m (fun i => phi (c i) mu alpha (tstar (c i) mu alpha))
  <= sumn m (fun i => phi (c i) mu alpha (t i)).
Proof.
  intros Hmu Ha Hc Ht. induction m as [|m IH]; simpl; [lra|].
  pose proof (mode_min_global (c m) mu alpha (t m) (Hc m) Hmu Ha (Ht m)). lra.
Qed.

(* (6) rearrangement step used in the Abel-summation argument (two modes). *)
Theorem two_mode_rearrangement (c1 c2 t1 t2 : R) :
  c1 <= c2 -> t2 <= t1 -> c1 * t1 + c2 * t2 <= c1 * t2 + c2 * t1.
Proof. intros. nra. Qed.

(* (7) predictor vs no predictor: per-mode cost 1 - rho^2 never exceeds 2(1 - rho),
   hence every mode active without predictor is active with predictor. *)
Theorem predictor_cost_le (rho : R) : -1 <= rho <= 1 -> 1 - rho * rho <= 2 * (1 - rho).
Proof. intros. nra. Qed.

Theorem rank_predictor_ge (rho mu alpha : R) :
  -1 <= rho <= 1 -> 2 * (1 - rho) < mu * alpha / 2 -> 1 - rho * rho < mu * alpha / 2.
Proof. intros. nra. Qed.

(* (8) Part C: rotation world, n = 2, d = 1.  Sigma = I, E[x' x^T] = rho * Rot(theta),
   (cs, sn) = (cos theta, sin theta).  W = (w1 w2), predictor p (scalar).
   The expected prediction loss E (p w.x - w.x')^2 is the polynomial below. *)
Definition rot_loss (rho cs sn p w1 w2 : R) : R :=
  p * p * (w1 * w1 + w2 * w2)
  - 2 * p * rho * (w1 * (cs * w1 - sn * w2) + w2 * (sn * w1 + cs * w2))
  + (w1 * w1 + w2 * w2).

Theorem rotation_d1_pred_loss (rho cs sn p w1 w2 : R) :
  rot_loss rho cs sn p w1 w2 =
  (w1 * w1 + w2 * w2) * ((p - rho * cs) * (p - rho * cs) + (1 - rho * rho * cs * cs)).
Proof. unfold rot_loss. ring. Qed.

Theorem rotation_d1_lower_bound (rho cs sn p w1 w2 mu alpha : R) :
  0 < mu -> 0 < alpha -> cs * cs + sn * sn = 1 -> -1 <= rho <= 1 ->
  rho * rho * cs * cs < 1 ->
  phi (1 - rho * rho * cs * cs) mu alpha (tstar (1 - rho * rho * cs * cs) mu alpha)
  <= rot_loss rho cs sn p w1 w2 - mu / 2 * ln (1 + alpha * (w1 * w1 + w2 * w2)).
Proof.
  intros Hmu Ha Hcs Hrho Hlt.
  assert (Hc : 0 < 1 - rho * rho * cs * cs) by lra.
  assert (Ht : 0 <= w1 * w1 + w2 * w2) by nra.
  pose proof (mode_min_global _ mu alpha _ Hc Hmu Ha Ht) as H.
  rewrite rotation_d1_pred_loss.
  remember (w1 * w1 + w2 * w2) as t eqn:Et.
  remember (1 - rho * rho * cs * cs) as c eqn:Ec.
  remember (tstar c mu alpha) as s eqn:Es.
  unfold phi in H |- *.
  pose proof (Rle_0_sqr (p - rho * cs)) as Hsq. unfold Rsqr in Hsq.
  pose proof (Rmult_le_pos _ _ Ht Hsq) as Hprod.
  remember (ln (1 + alpha * t)) as L eqn:EL.
  remember ((p - rho * cs) * (p - rho * cs)) as q eqn:Eq.
  assert (E : t * (q + c) = t * q + c * t) by ring.
  rewrite E. lra.
Qed.

(* quarter turn (cs = 0): if mu*alpha <= 2 the objective is > 0 = value at W = 0
   for every W <> 0 and every p, whatever rho in [-1,1] (even rho = 1, deterministic). *)
Theorem rotation_quarter_turn_collapse (rho sn p w1 w2 mu alpha : R) :
  0 < mu -> 0 < alpha -> mu * alpha <= 2 -> sn * sn = 1 -> -1 <= rho <= 1 ->
  w1 * w1 + w2 * w2 <> 0 ->
  0 < rot_loss rho 0 sn p w1 w2 - mu / 2 * ln (1 + alpha * (w1 * w1 + w2 * w2)).
Proof.
  intros Hmu Ha Hma Hsn Hrho Hw.
  set (t := w1 * w1 + w2 * w2) in *.
  assert (Ht : 0 < t) by (unfold t in *; nra).
  rewrite rotation_d1_pred_loss. fold t.
  assert (Hy : 0 < 1 + alpha * t) by nra.
  assert (Hy1 : 1 + alpha * t <> 1) by nra.
  pose proof (ln_lt_sub1 _ Hy Hy1) as Hln.
  assert (mu / 2 * ln (1 + alpha * t) < mu / 2 * (alpha * t)).
  { apply Rmult_lt_compat_l; lra. }
  assert (0 <= t * (p * p)) by (apply Rmult_le_pos; [lra|nra]).
  nra.
Qed.
