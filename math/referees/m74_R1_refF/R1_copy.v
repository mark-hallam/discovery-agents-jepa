(* MAIN: g_at_one g_at_zero g_strict_decr g_strict_incr g_pos g_lt_sup g_below_collapse g_above_collapse sup_over_collapse_ratio *)
(* R1: deterministic core of the scale law of population SIGReg.
   For z ~ N(0, c^2 I_d) the population SIGReg equals sqrt(2 pi) * g (c^2) (written proof, Gaussian integrals).
   Here g is studied as a real function: zero at 1, strictly decreasing on [0,1], strictly increasing on [1,oo),
   below its supremum 1/sqrt 3, and compared with the collapsed value g 0 = 1 - sqrt 2 + 1/sqrt 3. *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

Definition g (v : R) : R := / sqrt (1 + 2 * v) - 2 / sqrt (2 + v) + / sqrt 3.

Lemma g_at_one : g 1 = 0.
Proof.
  unfold g. replace (1 + 2 * 1) with 3 by ring. replace (2 + 1) with 3 by ring.
  assert (H : 0 < sqrt 3) by (apply sqrt_lt_R0; lra).
  field. lra.
Qed.

Lemma g_at_zero : g 0 = 1 - sqrt 2 + / sqrt 3.
Proof.
  unfold g. replace (1 + 2 * 0) with 1 by ring. replace (2 + 0) with 2 by ring.
  rewrite sqrt_1.
  assert (H2 : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (H22 : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  replace (2 / sqrt 2) with (sqrt 2).
  - field. apply Rgt_not_eq. apply sqrt_lt_R0; lra.
  - apply Rmult_eq_reg_r with (sqrt 2); [ | lra ].
    field_simplify; lra.
Qed.

(* difference of inverse square roots *)
Lemma inv_diff (p q : R) : 0 < p -> 0 < q -> / p - / q = (q * q - p * p) / (p * q * (p + q)).
Proof. intros Hp Hq. field. repeat split; lra. Qed.

Lemma g_diff (v w : R) : 0 <= v -> 0 <= w ->
  g w - g v = 2 * (w - v) * ( / (sqrt (2 + v) * sqrt (2 + w) * (sqrt (2 + v) + sqrt (2 + w)))
                            - / (sqrt (1 + 2 * v) * sqrt (1 + 2 * w) * (sqrt (1 + 2 * v) + sqrt (1 + 2 * w)))).
Proof.
  intros Hv Hw. unfold g.
  assert (Hp : 0 < sqrt (1 + 2 * v)) by (apply sqrt_lt_R0; lra).
  assert (Hq : 0 < sqrt (1 + 2 * w)) by (apply sqrt_lt_R0; lra).
  assert (Hr : 0 < sqrt (2 + v)) by (apply sqrt_lt_R0; lra).
  assert (Hs : 0 < sqrt (2 + w)) by (apply sqrt_lt_R0; lra).
  assert (Hpp : sqrt (1 + 2 * v) * sqrt (1 + 2 * v) = 1 + 2 * v) by (apply sqrt_sqrt; lra).
  assert (Hqq : sqrt (1 + 2 * w) * sqrt (1 + 2 * w) = 1 + 2 * w) by (apply sqrt_sqrt; lra).
  assert (Hrr : sqrt (2 + v) * sqrt (2 + v) = 2 + v) by (apply sqrt_sqrt; lra).
  assert (Hss : sqrt (2 + w) * sqrt (2 + w) = 2 + w) by (apply sqrt_sqrt; lra).
  set (p := sqrt (1 + 2 * v)) in *. set (q := sqrt (1 + 2 * w)) in *.
  set (r := sqrt (2 + v)) in *. set (s := sqrt (2 + w)) in *.
  assert (E1 : / q - / p = (p * p - q * q) / (q * p * (q + p))) by (apply inv_diff; assumption).
  assert (E2 : / r - / s = (s * s - r * r) / (r * s * (r + s))) by (apply inv_diff; assumption).
  replace (/ q - 2 / s + / sqrt 3 - (/ p - 2 / r + / sqrt 3))
    with ((/ q - / p) + 2 * (/ r - / s)) by (unfold Rdiv; ring).
  rewrite E1, E2, Hpp, Hqq, Hrr, Hss.
  field. repeat split; lra.
Qed.

Lemma prod_lt (p q r s : R) : 0 < r -> 0 < s -> r <= p -> s < q ->
  r * s * (r + s) < p * q * (p + q).
Proof.
  intros Hr Hs Hrp Hsq.
  assert (A : r * s < p * q).
  { apply Rle_lt_trans with (p * s).
    - apply Rmult_le_compat_r; lra.
    - apply Rmult_lt_compat_l; lra. }
  assert (B : r + s < p + q) by lra.
  assert (C : 0 < r * s) by (apply Rmult_lt_0_compat; assumption).
  apply Rmult_gt_0_lt_compat; lra.
Qed.

Lemma prod_pos (r s : R) : 0 < r -> 0 < s -> 0 < r * s * (r + s).
Proof.
  intros Hr Hs. apply Rmult_lt_0_compat; [ apply Rmult_lt_0_compat; assumption | lra ].
Qed.

Lemma final_step (d A B X : R) : 0 < d -> 0 < A -> A < B -> X = 2 * d * (/ A - / B) -> 0 < X.
Proof.
  intros Hd HA HAB ->.
  assert (I : / B < / A).
  { apply Rinv_lt_contravar; [ apply Rmult_lt_0_compat; lra | exact HAB ]. }
  apply Rmult_lt_0_compat; lra.
Qed.

Lemma g_strict_incr (v w : R) : 1 <= v -> v < w -> g v < g w.
Proof.
  intros Hv Hvw.
  assert (D := g_diff v w ltac:(lra) ltac:(lra)).
  assert (Hr : 0 < sqrt (2 + v)) by (apply sqrt_lt_R0; lra).
  assert (Hs : 0 < sqrt (2 + w)) by (apply sqrt_lt_R0; lra).
  assert (Hrp : sqrt (2 + v) <= sqrt (1 + 2 * v)) by (apply sqrt_le_1_alt; lra).
  assert (Hsq : sqrt (2 + w) < sqrt (1 + 2 * w)) by (apply sqrt_lt_1_alt; lra).
  assert (P := prod_lt _ _ _ _ Hr Hs Hrp Hsq).
  assert (Pos := prod_pos _ _ Hr Hs).
  assert (F := final_step (w - v) _ _ _ ltac:(lra) Pos P D).
  lra.
Qed.

Lemma g_strict_decr (v w : R) : 0 <= v -> v < w -> w <= 1 -> g w < g v.
Proof.
  intros Hv Hvw Hw.
  assert (D := g_diff w v ltac:(lra) ltac:(lra)).
  assert (Hp : 0 < sqrt (1 + 2 * v)) by (apply sqrt_lt_R0; lra).
  assert (Hq : 0 < sqrt (1 + 2 * w)) by (apply sqrt_lt_R0; lra).
  assert (Hqs : sqrt (1 + 2 * w) <= sqrt (2 + w)) by (apply sqrt_le_1_alt; lra).
  assert (Hpr : sqrt (1 + 2 * v) < sqrt (2 + v)) by (apply sqrt_lt_1_alt; lra).
  assert (P := prod_lt _ _ _ _ Hq Hp Hqs Hpr).
  assert (Pos := prod_pos _ _ Hq Hp).
  (* g v - g w = 2 (v - w) (/R - /P) = 2 (w - v) (/P - /R) with P < R *)
  assert (D' : g v - g w = 2 * (w - v) *
     (/ (sqrt (1 + 2 * w) * sqrt (1 + 2 * v) * (sqrt (1 + 2 * w) + sqrt (1 + 2 * v)))
      - / (sqrt (2 + w) * sqrt (2 + v) * (sqrt (2 + w) + sqrt (2 + v))))).
  { rewrite D. ring. }
  assert (F := final_step (w - v) _ _ _ ltac:(lra) Pos P D').
  lra.
Qed.

(* v = 1 is the unique zero and the global minimum on [0,oo) *)
Lemma g_pos (v : R) : 0 <= v -> v <> 1 -> 0 < g v.
Proof.
  intros Hv Hne. rewrite <- g_at_one.
  destruct (Rlt_le_dec v 1) as [H | H].
  - apply g_strict_decr; lra.
  - apply g_strict_incr; lra.
Qed.

(* the supremum 1/sqrt 3 (the c -> oo limit) is never attained *)
Lemma g_lt_sup (v : R) : 0 <= v -> g v < / sqrt 3.
Proof.
  intros Hv. unfold g.
  assert (Hp : 0 < sqrt (1 + 2 * v)) by (apply sqrt_lt_R0; lra).
  assert (Hr : 0 < sqrt (2 + v)) by (apply sqrt_lt_R0; lra).
  assert (Hpp : sqrt (1 + 2 * v) * sqrt (1 + 2 * v) = 1 + 2 * v) by (apply sqrt_sqrt; lra).
  assert (Hrr : sqrt (2 + v) * sqrt (2 + v) = 2 + v) by (apply sqrt_sqrt; lra).
  set (p := sqrt (1 + 2 * v)) in *. set (r := sqrt (2 + v)) in *.
  assert (Hrp : r < 2 * p) by nra.
  assert (E : / p - 2 / r = (r - 2 * p) / (p * r)) by (field; lra).
  assert (N : (r - 2 * p) / (p * r) < 0).
  { apply Rmult_lt_reg_r with (p * r); [nra | ]. field_simplify; [ lra | lra ]. }
  lra.
Qed.

(* comparison with the collapsed encoder: threshold v* in (6.7158, 6.7159) *)
Lemma g_below_collapse (v : R) : 0 < v -> v <= 67158 / 10000 -> g v < g 0.
Proof.
  intros Hv Hv2.
  destruct (Rle_lt_dec v 1) as [H | H].
  - apply g_strict_decr; lra.
  - assert (A : g v <= g (67158 / 10000)).
    { destruct (Req_dec v (67158 / 10000)) as [-> | Hne]; [lra | ].
      left. apply g_strict_incr; lra. }
    assert (B : g (67158 / 10000) < g 0).
    { unfold g. interval with (i_prec 60). }
    lra.
Qed.

Lemma g_above_collapse (v : R) : 67159 / 10000 <= v -> g 0 < g v.
Proof.
  intros Hv.
  assert (B : g 0 < g (67159 / 10000)).
  { unfold g. interval with (i_prec 60). }
  destruct (Req_dec v (67159 / 10000)) as [-> | Hne]; [lra | ].
  assert (A : g (67159 / 10000) < g v) by (apply g_strict_incr; lra).
  lra.
Qed.

(* ratio between the large-scale limit and the collapsed value *)
Lemma sup_over_collapse_ratio : / sqrt 3 / g 0 = / (1 + sqrt 3 - sqrt 6).
Proof.
  rewrite g_at_zero.
  assert (H3 : 0 < sqrt 3) by (apply sqrt_lt_R0; lra).
  assert (H2 : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (H6 : sqrt 6 = sqrt 2 * sqrt 3) by (rewrite <- sqrt_mult by lra; f_equal; ring).
  assert (N1 : 1 - sqrt 2 + / sqrt 3 > 0) by interval.
  assert (N2 : 1 + sqrt 3 - sqrt 2 * sqrt 3 > 0) by interval.
  rewrite H6. field. repeat split; try lra.
Qed.
