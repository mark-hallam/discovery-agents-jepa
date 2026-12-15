(* MAIN: coding_rate_mode_opt coding_rate_mode_inactive coding_rate_mode_unique moments_mode_opt predictor_mode_cost predictor_cost_le_identity predictor_selects_abs rearrangement_two critical_coupling_rate example_three_way *)
(* R1: deterministic scalar core of "linear JEPA + coding rate: exact minimisers
   with identity and with trained predictor".  After the matrix reduction of the
   written proof (Steps 1-6), the objective is bounded below by a sum over modes of
       f_c(g) = c * g - (mu/2) * ln (1 + alpha * g),   g >= 0,
   with mode cost c = 2(1-rho) (identity predictor) or c = 1 - rho^2 (trained
   predictor).  This file proves the per-mode global minimisation, its uniqueness,
   the moments-only analogue, the per-mode regression identity that turns the
   trained predictor into cost 1 - rho^2, the comparison of the two costs, the
   two-mode rearrangement inequality, the critical-coupling identity and the
   numbers of the three-way separation example. *)
From Coq Require Import Reals Lra Psatz.
Local Open Scope R_scope.

Lemma ln_le_sub1 (y : R) : 0 < y -> ln y <= y - 1.
Proof.
  intros Hy. pose proof (exp_ineq1_le (ln y)) as H.
  rewrite exp_ln in H by exact Hy. lra.
Qed.

(* per-mode objective *)
Definition f (c mu alpha g : R) : R := c * g - (mu / 2) * ln (1 + alpha * g).
(* claimed optimal variance and optimal value in the active regime c < mu*alpha/2 *)
Definition gstar (c mu alpha : R) : R := mu / (2 * c) - / alpha.
Definition phi (c mu alpha : R) : R :=
  mu / 2 - c / alpha - (mu / 2) * ln (mu * alpha / (2 * c)).

(* the claimed minimiser is feasible and attains phi *)
Lemma gstar_value (c mu alpha : R) :
  0 < c -> 0 < mu -> 0 < alpha ->
  f c mu alpha (gstar c mu alpha) = phi c mu alpha.
Proof.
  intros Hc Hmu Ha. unfold f, gstar, phi.
  replace (1 + alpha * (mu / (2 * c) - / alpha)) with (mu * alpha / (2 * c)) by (field; lra).
  field; lra.
Qed.

Lemma gstar_pos (c mu alpha : R) :
  0 < c -> 0 < mu -> 0 < alpha -> c < mu * alpha / 2 -> 0 < gstar c mu alpha.
Proof.
  intros Hc Hmu Ha Hact. unfold gstar.
  assert (H : mu / (2 * c) - / alpha = (mu * alpha - 2 * c) / (2 * c * alpha)) by (field; lra).
  rewrite H. apply Rdiv_lt_0_compat; nra.
Qed.

(* Active mode: for every variance g >= 0, f(g) >= phi  (global per-mode minimum). *)
Theorem coding_rate_mode_opt (c mu alpha g : R) :
  0 < c -> 0 < mu -> 0 < alpha -> 0 <= g ->
  phi c mu alpha <= f c mu alpha g.
Proof.
  intros Hc Hmu Ha Hg. unfold f, phi.
  set (t := 1 + alpha * g).
  assert (Ht : 0 < t) by (unfold t; nra).
  set (k := mu * alpha / (2 * c)).
  assert (Hk : 0 < k) by (unfold k; apply Rdiv_lt_0_compat; nra).
  assert (Hq : 0 < t / k) by (apply Rdiv_lt_0_compat; assumption).
  pose proof (ln_le_sub1 (t / k) Hq) as H.
  assert (Hln : ln (t / k) = ln t - ln k).
  { unfold Rdiv. rewrite ln_mult by (try assumption; apply Rinv_0_lt_compat; assumption).
    rewrite ln_Rinv by assumption. ring. }
  rewrite Hln in H.
  assert (Htk : t / k = 2 * c * t / (mu * alpha)) by (unfold k; field; lra).
  assert (Hcg : c * g = c * t / alpha - c / alpha) by (unfold t; field; lra).
  rewrite Hcg.
  assert (Hm : (mu / 2) * (t / k) = c * t / alpha) by (rewrite Htk; field; lra).
  assert (Hmul : (mu / 2) * (ln t - ln k) <= (mu / 2) * (t / k - 1)) by (apply Rmult_le_compat_l; lra).
  lra.
Qed.

(* Inactive mode: if c >= mu*alpha/2 then f(g) >= 0 = f(0): the mode is switched off. *)
Theorem coding_rate_mode_inactive (c mu alpha g : R) :
  0 < mu -> 0 < alpha -> mu * alpha / 2 <= c -> 0 <= g ->
  0 <= f c mu alpha g /\ f c mu alpha 0 = 0.
Proof.
  intros Hmu Ha Hc Hg. split.
  - unfold f.
    assert (Ht : 0 < 1 + alpha * g) by nra.
    pose proof (ln_le_sub1 (1 + alpha * g) Ht) as H.
    assert (Hmul : (mu / 2) * ln (1 + alpha * g) <= (mu / 2) * (alpha * g)).
    { apply Rmult_le_compat_l; lra. }
    assert (Hcg : mu * alpha / 2 * g <= c * g) by (apply Rmult_le_compat_r; lra).
    lra.
  - unfold f. replace (1 + alpha * 0) with 1 by ring. rewrite ln_1. ring.
Qed.

(* Uniqueness of the per-mode minimiser: f is strictly convex, so any g >= 0
   with f(g) <= f(g0) where g0 is a stationary point (c*(1+alpha*g0) = mu*alpha/2)
   must equal g0.  Stated via the exact gap identity
     f(g) - f(g0) >= (mu/2) * ( u - ln(1+u) ),  u = alpha*(g-g0)/(1+alpha*g0),
   and u - ln(1+u) > 0 unless u = 0. *)
Lemma ln_lt_sub1 (y : R) : 0 < y -> y <> 1 -> ln y < y - 1.
Proof.
  intros Hy Hne.
  assert (Hnz : ln y <> 0).
  { intro Hz. apply Hne. rewrite <- (exp_ln y Hy). rewrite Hz. apply exp_0. }
  pose proof (exp_ineq1 (ln y) Hnz) as H. rewrite exp_ln in H by exact Hy. lra.
Qed.

Theorem coding_rate_mode_unique (c mu alpha g : R) :
  0 < c -> 0 < mu -> 0 < alpha -> 0 <= g ->
  c < mu * alpha / 2 ->
  f c mu alpha g <= phi c mu alpha -> g = gstar c mu alpha.
Proof.
  intros Hc Hmu Ha Hg Hact Hle.
  destruct (Req_dec g (gstar c mu alpha)) as [E | NE]; [exact E | exfalso].
  unfold f, phi in Hle.
  set (t := 1 + alpha * g) in *.
  assert (Ht : 0 < t) by (unfold t; nra).
  set (k := mu * alpha / (2 * c)) in *.
  assert (Hk : 0 < k) by (unfold k; apply Rdiv_lt_0_compat; nra).
  assert (Hq : 0 < t / k) by (apply Rdiv_lt_0_compat; assumption).
  assert (Hne1 : t / k <> 1).
  { intro Heq. apply NE. unfold gstar.
    assert (Htk : t = k) by (apply (Rmult_eq_reg_r (/ k)); [ | apply Rinv_neq_0_compat; lra];
                             unfold Rdiv in Heq; rewrite Heq; field; lra).
    unfold t, k in Htk.
    assert (g = (mu * alpha / (2 * c) - 1) / alpha) by (rewrite <- Htk; field; lra).
    rewrite H. field; lra. }
  pose proof (ln_lt_sub1 (t / k) Hq Hne1) as H.
  assert (Hln : ln (t / k) = ln t - ln k).
  { unfold Rdiv. rewrite ln_mult by (try assumption; apply Rinv_0_lt_compat; assumption).
    rewrite ln_Rinv by assumption. ring. }
  rewrite Hln in H.
  assert (Htk : t / k = 2 * c * t / (mu * alpha)) by (unfold k; field; lra).
  assert (Hcg : c * g = c * t / alpha - c / alpha) by (unfold t; field; lra).
  rewrite Hcg in Hle.
  assert (Hm : (mu / 2) * (t / k) = c * t / alpha) by (rewrite Htk; field; lra).
  assert (Hmul : (mu / 2) * (ln t - ln k) < (mu / 2) * (t / k - 1)) by (apply Rmult_lt_compat_l; lra).
  lra.
Qed.

(* Moments-only (VICReg-style, isotropic weights) per-mode problem:
   c*g + nu*(g-1)^2 over g >= 0. *)
Theorem moments_mode_opt (c nu g : R) :
  0 < nu -> 0 <= c -> 0 <= g ->
  (c < 2 * nu -> c - c * c / (4 * nu) <= c * g + nu * (g - 1) * (g - 1)) /\
  (2 * nu <= c -> nu <= c * g + nu * (g - 1) * (g - 1)) /\
  (c * (1 - c / (2 * nu)) + nu * ((1 - c / (2 * nu)) - 1) * ((1 - c / (2 * nu)) - 1)
     = c - c * c / (4 * nu)).
Proof.
  intros Hnu Hc Hg. repeat split.
  - intros _.
    assert (E : c * g + nu * (g - 1) * (g - 1) - (c - c * c / (4 * nu))
                = nu * (g - (1 - c / (2 * nu))) * (g - (1 - c / (2 * nu)))) by (field; lra).
    assert (0 <= nu * (g - (1 - c / (2 * nu))) * (g - (1 - c / (2 * nu)))).
    { rewrite Rmult_assoc. apply Rmult_le_pos; [lra | apply Rle_0_sqr]. }
    lra.
  - intros H. nra.
  - field; lra.
Qed.

(* Trained predictor, one mode: with unit-variance canonical variates of
   correlation rho, embedding gain^2 = g and predictor gain p, the prediction loss
   is g*(p^2 - 2 p rho + 1) >= g*(1 - rho^2), with equality at p = rho. *)
Theorem predictor_mode_cost (g p rho : R) :
  0 <= g ->
  g * (1 - rho * rho) <= g * (p * p - 2 * p * rho + 1) /\
  g * (rho * rho - 2 * rho * rho + 1) = g * (1 - rho * rho).
Proof.
  intros Hg. split; [ | ring].
  apply Rmult_le_compat_l; [exact Hg | ].
  pose proof (Rle_0_sqr (p - rho)) as H. unfold Rsqr in H. lra.
Qed.

(* The trained predictor makes every mode (weakly) cheaper: 1-rho^2 <= 2(1-rho),
   with equality only at rho = 1. *)
Theorem predictor_cost_le_identity (rho : R) :
  1 - rho * rho <= 2 * (1 - rho) /\ (1 - rho * rho = 2 * (1 - rho) -> rho = 1).
Proof.
  split.
  - pose proof (Rle_0_sqr (1 - rho)) as H. unfold Rsqr in H. lra.
  - intros H. assert (E : (1 - rho) * (1 - rho) = 0) by lra.
    apply Rmult_integral in E. lra.
Qed.

(* Selection flip: identity predictor ranks modes by signed rho (cost 2(1-rho)),
   trained predictor by |rho| (cost 1-rho^2).  If rho2 < 0, rho1 >= 0 and
   |rho2| > rho1, then mode 1 is cheaper for the identity predictor and mode 2 is
   cheaper for the trained predictor. *)
Theorem predictor_selects_abs (rho1 rho2 : R) :
  0 <= rho1 -> rho2 < 0 -> rho1 < - rho2 ->
  2 * (1 - rho1) < 2 * (1 - rho2) /\ 1 - rho2 * rho2 < 1 - rho1 * rho1.
Proof.
  intros H1 H2 H3. split; [lra | ].
  assert (0 < (- rho2 - rho1) * (- rho2 + rho1)) by (apply Rmult_lt_0_compat; lra).
  lra.
Qed.

(* Two-mode core of the trace (rearrangement) inequality used in Step 3:
   for a doubly stochastic mixing weight w in [0,1], costs a1 <= a2 and
   variances g1 >= g2,   a1 g1 + a2 g2 <= sum_ij a_i g_j D_ij. *)
Theorem rearrangement_two (a1 a2 g1 g2 w : R) :
  a1 <= a2 -> g2 <= g1 -> 0 <= w <= 1 ->
  a1 * g1 + a2 * g2 <=
  a1 * (w * g1 + (1 - w) * g2) + a2 * ((1 - w) * g1 + w * g2).
Proof.
  intros Ha Hg Hw.
  assert (0 <= (1 - w) * ((a2 - a1) * (g1 - g2))).
  { apply Rmult_le_pos; [lra | apply Rmult_le_pos; lra]. }
  lra.
Qed.

(* Critical coupling mu*alpha = 2 with trained predictor (c = 1 - rho^2):
   optimal variance is rho^2/((1-rho^2) alpha), and the mode's coding rate
   (1/2) ln(1 + alpha gstar) equals -(1/2) ln(1-rho^2), the Gaussian mutual
   information of a pair with correlation rho; prediction loss is rho^2/alpha. *)
Theorem critical_coupling_rate (rho alpha : R) :
  0 < alpha -> rho * rho < 1 ->
  let c := 1 - rho * rho in
  let mu := 2 / alpha in
  gstar c mu alpha = rho * rho / ((1 - rho * rho) * alpha) /\
  / 2 * ln (1 + alpha * gstar c mu alpha) = - / 2 * ln (1 - rho * rho) /\
  c * gstar c mu alpha = rho * rho / alpha.
Proof.
  intros Ha Hr c mu. unfold c, mu, gstar.
  assert (Hc : 0 < 1 - rho * rho) by lra.
  repeat split.
  - field; lra.
  - replace (1 + alpha * (2 / alpha / (2 * (1 - rho * rho)) - / alpha))
      with (/ (1 - rho * rho)) by (field; lra).
    rewrite ln_Rinv by exact Hc. ring.
  - field; lra.
Qed.

(* Numbers of the three-way separation example: Sigma = diag(4,1,1),
   C = diag(0.4,0.5,-0.9), so rho = (1/10, 1/2, -9/10); mu = 1, alpha = 4, d = 1.
   Identity predictor: mode 2 is strictly cheapest and active, variance 1/4.
   Trained predictor:  mode 3 is strictly cheapest and active, variance 1/0.38 - 1/4.
   PCA: mode 1 has strictly the largest variance. *)
Theorem example_three_way :
  let r1 := 1 / 10 in let r2 := 1 / 2 in let r3 := - (9 / 10) in
  (2 * (1 - r2) < 2 * (1 - r1) /\ 2 * (1 - r2) < 2 * (1 - r3) /\ 2 * (1 - r2) < 1 * 4 / 2) /\
  (1 - r3 * r3 < 1 - r1 * r1 /\ 1 - r3 * r3 < 1 - r2 * r2 /\ 1 - r3 * r3 < 1 * 4 / 2) /\
  gstar (2 * (1 - r2)) 1 4 = 1 / 4 /\
  gstar (1 - r3 * r3) 1 4 = 100 / 38 - 1 / 4 /\
  (1 < 4).
Proof.
  cbv zeta. unfold gstar. repeat split; try lra; field.
Qed.
