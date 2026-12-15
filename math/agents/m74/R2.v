(* MAIN: F_at_zero F_at_one_pos pointwise_remainder moment_sandwich dimension_rate const_identity *)
(* R2: deterministic core of the d^-4 law for the population SIGReg of the identity-covariance
   two-class Gaussian embedding. The Gaussian integrals and the average over the sphere are in the written proof. *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

Lemma abs_inv (x y : R) : Rabs x <= y -> - y <= x <= y.
Proof. intros H. unfold Rabs in H. destruct (Rcase_abs x); lra. Qed.
Lemma abs_intro (x y : R) : - y <= x <= y -> Rabs x <= y.
Proof. intros H. unfold Rabs. destruct (Rcase_abs x); lra. Qed.

(* per-direction closed form: S(u) = sqrt(2 pi) * F (beta^2), beta = <u, nu> *)
Definition F (x : R) : R :=
  (1 + exp (- (2 * x) / (3 - 2 * x))) / (2 * sqrt (3 - 2 * x))
  - 2 * exp (- x / (2 * (3 - x))) / sqrt (3 - x) + / sqrt 3.

(* chance-level encoder (beta = 0): the loss is exactly zero *)
Lemma F_at_zero : F 0 = 0.
Proof.
  unfold F.
  replace (- (2 * 0) / (3 - 2 * 0)) with 0 by (field; lra).
  replace (- 0 / (2 * (3 - 0))) with 0 by (field; lra).
  replace (3 - 2 * 0) with 3 by ring. replace (3 - 0) with 3 by ring.
  rewrite exp_0.
  assert (H : 0 < sqrt 3) by (apply sqrt_lt_R0; lra).
  field. lra.
Qed.

(* perfectly separating direction (beta = 1): strictly positive loss, sqrt(2 pi) F 1 = 0.10935... *)
Lemma F_at_one_pos : 109 / 1000 < sqrt (2 * PI) * F 1 < 110 / 1000.
Proof. unfold F. split; interval with (i_prec 60). Qed.

(* pointwise step of the remainder bound: h = cos(s) e^{s^2/2} - 1 with s = b t,
   th = h + s^4/12 its remainder, Th = Theta(t) the majorant *)
Lemma pointwise_remainder (b t s h th Th : R) :
  0 <= b <= 1 -> s = b * t -> h = - s ^ 4 / 12 + th -> 0 <= Th -> Rabs th <= b ^ 6 * Th ->
  Rabs (h ^ 2 - b ^ 8 * t ^ 8 / 144) <= b ^ 10 * (t ^ 4 * Th / 6 + Th ^ 2).
Proof.
  intros Hb -> -> HTh Hth.
  apply abs_inv in Hth.
  set (T := b ^ 6 * Th) in *.
  assert (HT : 0 <= T) by lra.
  assert (Hs4 : 0 <= (b * t) ^ 4).
  { replace ((b * t) ^ 4) with (((b * t) ^ 2) ^ 2) by ring. apply pow2_ge_0. }
  assert (E : (- (b * t) ^ 4 / 12 + th) ^ 2 - b ^ 8 * t ^ 8 / 144 = - ((b * t) ^ 4 * th) / 6 + th ^ 2) by field.
  rewrite E.
  assert (A1 : - ((b * t) ^ 4 * T) <= (b * t) ^ 4 * th <= (b * t) ^ 4 * T).
  { split.
    - replace (- ((b * t) ^ 4 * T)) with ((b * t) ^ 4 * (- T)) by ring. apply Rmult_le_compat_l; lra.
    - apply Rmult_le_compat_l; lra. }
  assert (A2 : 0 <= th ^ 2 <= T ^ 2).
  { split; [apply pow2_ge_0 | ].
    assert (0 <= (T - th) * (T + th)) by (apply Rmult_le_pos; lra). lra. }
  assert (A3 : (b * t) ^ 4 * T / 6 + T ^ 2 <= b ^ 10 * (t ^ 4 * Th / 6 + Th ^ 2)).
  { unfold T.
    assert (B10 : 0 <= b ^ 10) by (replace (b ^ 10) with ((b ^ 5) ^ 2) by ring; apply pow2_ge_0).
    assert (Th2 : 0 <= Th ^ 2) by apply pow2_ge_0.
    assert (P : 0 <= b ^ 10 * Th ^ 2) by (apply Rmult_le_pos; assumption).
    assert (Q : b ^ 10 * Th ^ 2 * (b * b) <= b ^ 10 * Th ^ 2 * 1).
    { apply Rmult_le_compat_l; [exact P | nra]. }
    replace ((b * t) ^ 4 * (b ^ 6 * Th) / 6 + (b ^ 6 * Th) ^ 2)
      with (b ^ 10 * (t ^ 4 * Th / 6) + b ^ 10 * Th ^ 2 * (b * b)) by field.
    lra. }
  apply abs_intro. lra.
Qed.

(* moments of B = u_1^2 for u uniform on the sphere of R^d:
   m4 = 105 / (d (d+2) (d+4) (d+6)),  m5 = 945 / (d (d+2) (d+4) (d+6) (d+8)) *)
Definition m4 (d : R) : R := 105 / (d * (d + 2) * (d + 4) * (d + 6)).
Definition m5 (d : R) : R := 945 / (d * (d + 2) * (d + 4) * (d + 6) * (d + 8)).

Lemma moment_sandwich (d : R) : 1 <= d ->
  105 - 1260 / d <= d ^ 4 * m4 d <= 105 /\ 0 <= d ^ 4 * m5 d <= 945 / d.
Proof.
  intros Hd. unfold m4, m5.
  assert (D0 : 0 < d * (d + 2) * (d + 4) * (d + 6)).
  { repeat apply Rmult_lt_0_compat; lra. }
  assert (E0 : 0 < d * (d + 2) * (d + 4) * (d + 6) * (d + 8)).
  { apply Rmult_lt_0_compat; lra. }
  assert (d2 : 0 <= d ^ 2) by apply pow2_ge_0.
  assert (d3 : 0 <= d ^ 3) by (replace (d ^ 3) with (d * d ^ 2) by ring; apply Rmult_le_pos; lra).
  assert (d4 : 0 <= d ^ 4) by (replace (d ^ 4) with ((d ^ 2) ^ 2) by ring; apply pow2_ge_0).
  assert (X1 : d ^ 4 * (105 / (d * (d + 2) * (d + 4) * (d + 6))) = 105 * (d ^ 4 / (d * (d + 2) * (d + 4) * (d + 6))))
    by (field; lra).
  assert (X2 : d ^ 4 * (945 / (d * (d + 2) * (d + 4) * (d + 6) * (d + 8))) = 945 * (d ^ 4 / (d * (d + 2) * (d + 4) * (d + 6) * (d + 8))))
    by (field; lra).
  rewrite X1, X2.
  assert (Q1 : d ^ 4 / (d * (d + 2) * (d + 4) * (d + 6)) <= 1).
  { apply Rle_div_l; [exact D0 | ]. ring_simplify. nra. }
  assert (Q2 : 1 - 12 / d <= d ^ 4 / (d * (d + 2) * (d + 4) * (d + 6))).
  { apply Rle_div_r; [exact D0 | ].
    replace ((1 - 12 / d) * (d * (d + 2) * (d + 4) * (d + 6))) with (d ^ 4 - 100 * d ^ 2 - 480 * d - 576) by (field; lra).
    nra. }
  assert (Q3 : d ^ 4 / (d * (d + 2) * (d + 4) * (d + 6) * (d + 8)) <= / d).
  { apply Rle_div_l; [exact E0 | ].
    replace (/ d * (d * (d + 2) * (d + 4) * (d + 6) * (d + 8))) with ((d + 2) * (d + 4) * (d + 6) * (d + 8)) by (field; lra).
    ring_simplify. nra. }
  assert (Q4 : 0 <= d ^ 4 / (d * (d + 2) * (d + 4) * (d + 6) * (d + 8))).
  { apply Rmult_le_pos; [exact d4 | left; apply Rinv_0_lt_compat; exact E0]. }
  unfold Rdiv in *. repeat split; lra.
Qed.

(* explicit rate of the d^-4 law: if W is within M a^10 m5(d) of c a^8 m4(d) then
   d^4 W is within (1260 c a^8 + 945 M a^10)/d of 105 c a^8 *)
Lemma dimension_rate (d W c M a : R) :
  1 <= d -> 0 <= c -> 0 <= M -> 0 <= a ->
  Rabs (W - c * a ^ 8 * m4 d) <= M * a ^ 10 * m5 d ->
  Rabs (d ^ 4 * W - 105 * (c * a ^ 8)) <= (1260 * (c * a ^ 8) + 945 * (M * a ^ 10)) / d.
Proof.
  intros Hd Hc HM Ha H.
  destruct (moment_sandwich d Hd) as [[S1 S2] [S3 S4]].
  apply abs_inv in H.
  assert (HA : 0 <= c * a ^ 8).
  { apply Rmult_le_pos; [exact Hc | replace (a ^ 8) with ((a ^ 4) ^ 2) by ring; apply pow2_ge_0]. }
  assert (HB : 0 <= M * a ^ 10).
  { apply Rmult_le_pos; [exact HM | replace (a ^ 10) with ((a ^ 5) ^ 2) by ring; apply pow2_ge_0]. }
  set (A := c * a ^ 8) in *. set (B := M * a ^ 10) in *.
  set (x := m4 d) in *. set (y := m5 d) in *.
  assert (p0 : 0 <= d ^ 4) by (replace (d ^ 4) with ((d ^ 2) ^ 2) by ring; apply pow2_ge_0).
  set (p := d ^ 4) in *.
  assert (U1 : p * (W - A * x) <= p * (B * y)) by (apply Rmult_le_compat_l; lra).
  assert (U2 : p * (- (B * y)) <= p * (W - A * x)) by (apply Rmult_le_compat_l; lra).
  assert (U3 : B * (p * y) <= B * (945 / d)) by (apply Rmult_le_compat_l; lra).
  assert (U4 : A * (105 - p * x) <= A * (1260 / d)) by (apply Rmult_le_compat_l; lra).
  assert (U5 : 0 <= A * (105 - p * x)) by (apply Rmult_le_pos; lra).
  apply abs_intro. unfold Rdiv in *. split; lra.
Qed.

(* the constant: 105 * (35/3888) = (35/36)^2, so 105 c = sqrt(2 pi/3) (35/36)^2 for c = sqrt(2 pi/3) 35/3888 *)
Lemma const_identity (k : R) : 105 * (k * (35 / 3888)) = k * (35 / 36) ^ 2.
Proof. field. Qed.
