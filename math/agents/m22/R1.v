(* MAIN: wf_active_optimal wf_active_attained wf_collapse_optimal wf_collapse_strict wf_unbounded pairing_two pairing_three water_level_nonneg_iff *)
(* R1: deterministic scalar core of the reverse water-filling law for linear JEPA
   with a coding-rate regulariser.
   Per-mode objective:  g(v) = m*v - (mu/2) * ln (1 + alpha*v),  v >= 0,
   where m is a generalised eigenvalue of (D, Sigma), v the embedding variance on that mode. *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

(* ln x <= x - 1 for x > 0 *)
Lemma ln_le_sub1 (x : R) : 0 < x -> ln x <= x - 1.
Proof.
  intros Hx.
  destruct (Rle_or_lt x 1) as [H|H].
  - destruct (Req_dec x 1) as [->|Hne]; [rewrite ln_1; lra|].
    assert (H1 : x < 1) by lra.
    pose proof (exp_ineq1 (x - 1)) as He.
    assert (Hlt : x < exp (x - 1)) by (assert (x - 1 <> 0) by lra; specialize (He H0); lra).
    apply ln_increasing in Hlt; [|lra]. rewrite ln_exp in Hlt. lra.
  - pose proof (exp_ineq1 (x - 1)) as He.
    assert (Hlt : x < exp (x - 1)) by (assert (x - 1 <> 0) by lra; specialize (He H0); lra).
    apply ln_increasing in Hlt; [|lra]. rewrite ln_exp in Hlt. lra.
Qed.

(* ln x < x - 1 for x > 0, x <> 1 *)
Lemma ln_lt_sub1 (x : R) : 0 < x -> x <> 1 -> ln x < x - 1.
Proof.
  intros Hx Hne.
  pose proof (exp_ineq1 (x - 1)) as He.
  assert (Hlt : x < exp (x - 1)) by (assert (x - 1 <> 0) by lra; specialize (He H); lra).
  apply ln_increasing in Hlt; [|lra]. rewrite ln_exp in Hlt. lra.
Qed.

(* (1) Active mode, m < mu*alpha/2: for every variance v >= 0 the per-mode objective is
   at least  mu/2 - m/alpha - (mu/2) ln (mu*alpha/(2m)). *)
Theorem wf_active_optimal (m mu alpha v : R) :
  0 < m -> 0 < mu -> 0 < alpha -> 0 <= v ->
  mu / 2 - m / alpha - mu / 2 * ln (mu * alpha / (2 * m))
    <= m * v - mu / 2 * ln (1 + alpha * v).
Proof.
  intros Hm Hmu Ha Hv.
  set (t := mu * alpha / (2 * m)).
  assert (Ht : 0 < t) by (unfold t; apply Rdiv_lt_0_compat; nra).
  assert (Hav : 0 <= alpha * v) by nra.
  assert (H1 : 0 < 1 + alpha * v) by lra.
  assert (Hq : 0 < (1 + alpha * v) / t) by (apply Rdiv_lt_0_compat; lra).
  pose proof (ln_le_sub1 _ Hq) as Hl.
  unfold Rdiv at 1 in Hl. rewrite ln_mult in Hl; [|lra|apply Rinv_0_lt_compat; lra].
  rewrite ln_Rinv in Hl; [|lra].
  assert (Hid : (1 + alpha * v) / t = 2 * m * (1 + alpha * v) / (mu * alpha)).
  { unfold t. field. repeat split; lra. }
  rewrite Hid in Hl.
  assert (Hid2 : mu / 2 * (2 * m * (1 + alpha * v) / (mu * alpha) - 1)
                 = m / alpha + m * v - mu / 2).
  { field. split; lra. }
  assert (Hmul : mu / 2 * (ln (1 + alpha * v) + - ln t)
                 <= mu / 2 * (2 * m * (1 + alpha * v) / (mu * alpha) - 1)).
  { apply Rmult_le_compat_l; lra. }
  rewrite Hid2 in Hmul. lra.
Qed.

(* (2) The bound is attained at the water level v* = mu/(2m) - 1/alpha. *)
Theorem wf_active_attained (m mu alpha : R) :
  0 < m -> 0 < mu -> 0 < alpha ->
  m * (mu / (2 * m) - 1 / alpha) - mu / 2 * ln (1 + alpha * (mu / (2 * m) - 1 / alpha))
  = mu / 2 - m / alpha - mu / 2 * ln (mu * alpha / (2 * m)).
Proof.
  intros Hm Hmu Ha.
  replace (1 + alpha * (mu / (2 * m) - 1 / alpha)) with (mu * alpha / (2 * m))
    by (field; split; lra).
  field. split; lra.
Qed.

(* the water level is a legal (nonnegative) variance, and positive, exactly below threshold *)
Theorem water_level_nonneg_iff (m mu alpha : R) :
  0 < m -> 0 < mu -> 0 < alpha ->
  (0 < mu / (2 * m) - 1 / alpha <-> m < mu * alpha / 2).
Proof.
  intros Hm Hmu Ha.
  assert (E : mu / (2 * m) - 1 / alpha = (mu * alpha / 2 - m) / (m * alpha)).
  { field. split; lra. }
  rewrite E. split; intros H.
  - assert (Hp : 0 < m * alpha) by nra.
    assert (0 < (mu * alpha / 2 - m) / (m * alpha) * (m * alpha)) by nra.
    replace ((mu * alpha / 2 - m) / (m * alpha) * (m * alpha)) with (mu * alpha / 2 - m) in H0
      by (field; split; lra).
    lra.
  - apply Rdiv_lt_0_compat; nra.
Qed.

(* (3) Inactive mode, m >= mu*alpha/2: the objective is >= 0 = its value at v = 0. *)
Theorem wf_collapse_optimal (m mu alpha v : R) :
  0 < mu -> 0 < alpha -> mu * alpha / 2 <= m -> 0 <= v ->
  0 <= m * v - mu / 2 * ln (1 + alpha * v).
Proof.
  intros Hmu Ha Hm Hv.
  assert (Hav : 0 <= alpha * v) by nra.
  assert (H1 : 0 < 1 + alpha * v) by lra.
  pose proof (ln_le_sub1 _ H1) as Hl.
  assert (mu / 2 * ln (1 + alpha * v) <= mu / 2 * (alpha * v)).
  { apply Rmult_le_compat_l; lra. }
  nra.
Qed.

(* ... and strictly positive for v > 0: zero variance is the unique optimum of an inactive mode *)
Theorem wf_collapse_strict (m mu alpha v : R) :
  0 < mu -> 0 < alpha -> mu * alpha / 2 <= m -> 0 < v ->
  0 < m * v - mu / 2 * ln (1 + alpha * v).
Proof.
  intros Hmu Ha Hm Hv.
  assert (Hav : 0 < alpha * v) by nra.
  assert (H1 : 0 < 1 + alpha * v) by lra.
  assert (Hne : 1 + alpha * v <> 1) by lra.
  pose proof (ln_lt_sub1 _ H1 Hne) as Hl.
  assert (mu / 2 * ln (1 + alpha * v) < mu / 2 * (alpha * v)).
  { apply Rmult_lt_compat_l; lra. }
  nra.
Qed.

(* (4) A perfectly predictable mode (m = 0) makes the objective unbounded below. *)
Theorem wf_unbounded (mu alpha B : R) :
  0 < mu -> 0 < alpha ->
  exists v : R, 0 <= v /\ 0 * v - mu / 2 * ln (1 + alpha * v) < - B.
Proof.
  intros Hmu Ha.
  exists ((exp (2 * Rabs B / mu + 1) - 1) / alpha).
  assert (Hpos : 0 <= 2 * Rabs B / mu + 1).
  { assert (0 <= Rabs B) by apply Rabs_pos.
    assert (0 <= 2 * Rabs B / mu) by (apply Rmult_le_pos; [lra|left; apply Rinv_0_lt_compat; lra]).
    lra. }
  assert (Hexp : 1 <= exp (2 * Rabs B / mu + 1)).
  { pose proof (exp_ineq1_le (2 * Rabs B / mu + 1)). lra. }
  split.
  - apply Rmult_le_pos; [lra|left; apply Rinv_0_lt_compat; lra].
  - replace (1 + alpha * ((exp (2 * Rabs B / mu + 1) - 1) / alpha))
      with (exp (2 * Rabs B / mu + 1)) by (field; lra).
    rewrite ln_exp.
    replace (0 * ((exp (2 * Rabs B / mu + 1) - 1) / alpha) - mu / 2 * (2 * Rabs B / mu + 1))
      with (- Rabs B - mu / 2) by (field; lra).
    pose proof (Rle_abs B). lra.
Qed.

(* (5) Pairing (trace) inequality, two modes: for a rotation (c,s), c^2+s^2=1, variances
   g1 >= g2 >= 0 and costs m1 <= m2,
   tr(V M V^T) = g1 (c^2 m1 + s^2 m2) + g2 (s^2 m1 + c^2 m2) >= g1 m1 + g2 m2. *)
Theorem pairing_two (g1 g2 m1 m2 c s : R) :
  g2 <= g1 -> m1 <= m2 -> c * c + s * s = 1 ->
  g1 * m1 + g2 * m2
    <= g1 * (c * c * m1 + s * s * m2) + g2 * (s * s * m1 + c * c * m2).
Proof.
  intros Hg Hm Hcs.
  assert (E : g1 * (c * c * m1 + s * s * m2) + g2 * (s * s * m1 + c * c * m2)
              - (g1 * m1 + g2 * m2) = (s * s) * ((g1 - g2) * (m2 - m1))).
  { replace (c * c) with (1 - s * s) by lra. ring. }
  assert (0 <= s * s) by nra.
  assert (0 <= (g1 - g2) * (m2 - m1)) by nra.
  assert (0 <= (s * s) * ((g1 - g2) * (m2 - m1))) by (apply Rmult_le_pos; assumption).
  lra.
Qed.

(* (6) The Abel-summation step of the trace inequality, three modes: if the weights a_i have
   partial sums dominated by those of g (a is majorised by g) and equal totals, and the costs
   are ascending, then sum m_i a_i >= sum m_i g_i. *)
Theorem pairing_three (a1 a2 a3 g1 g2 g3 m1 m2 m3 : R) :
  m1 <= m2 -> m2 <= m3 ->
  a1 <= g1 -> a1 + a2 <= g1 + g2 -> a1 + a2 + a3 = g1 + g2 + g3 ->
  m1 * g1 + m2 * g2 + m3 * g3 <= m1 * a1 + m2 * a2 + m3 * a3.
Proof.
  intros H12 H23 A1 A2 A3.
  assert (E : m1 * a1 + m2 * a2 + m3 * a3 - (m1 * g1 + m2 * g2 + m3 * g3)
              = (m2 - m1) * (g1 - a1) + (m3 - m2) * (g1 + g2 - (a1 + a2))
                + m3 * (a1 + a2 + a3 - (g1 + g2 + g3))).
  { ring. }
  assert (0 <= (m2 - m1) * (g1 - a1)) by (apply Rmult_le_pos; lra).
  assert (0 <= (m3 - m2) * (g1 + g2 - (a1 + a2))) by (apply Rmult_le_pos; lra).
  rewrite A3 in E. lra.
Qed.
