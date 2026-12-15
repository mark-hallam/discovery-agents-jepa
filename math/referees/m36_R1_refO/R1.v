(* MAIN: k_nonpos h_antitone Phi_mono single_crossing pos_part_bound neg_part_bound tail_antideriv tail_dominated Fcl_zero Fcl_incr *)
(* R1 (agent m36): deterministic core of "whitened SIGReg is increasing in probe accuracy". *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

(* h(x) = cos x * exp(x^2/2) - 1 ;  Phi = h^2 is the integrand profile of the proof (Step 4). *)
Definition h (x : R) : R := cos x * exp (x * x / 2) - 1.
Definition Phi (x : R) : R := h x * h x.
Definition k (x : R) : R := x * cos x - sin x.

Lemma antitone_from_deriv (f f' : R -> R) (a b : R) :
  a <= b ->
  (forall c, a <= c <= b -> is_derive f c (f' c)) ->
  (forall c, a <= c <= b -> f' c <= 0) ->
  f b <= f a.
Proof.
  intros [Hab|Hab] Hd Hs; [|subst; lra].
  destruct (MVT_cor2 f f' a b Hab) as [c [Hc1 Hc2]].
  - intros c Hc. apply is_derive_Reals. now apply Hd.
  - assert (f' c <= 0) by (apply Hs; lra). nra.
Qed.

Lemma k_nonpos (x : R) : 0 <= x <= PI -> x * cos x - sin x <= 0.
Proof.
  intros Hx.
  assert (H : k x <= k 0).
  { apply (antitone_from_deriv k (fun c => - c * sin c) 0 x); [lra| |].
    - intros c Hc. unfold k. auto_derive; [exact I | ring].
    - intros c Hc. assert (0 <= sin c) by (apply sin_ge_0; lra). nra. }
  unfold k in H. rewrite sin_0, cos_0 in H. lra.
Qed.

Lemma h_antitone (x y : R) : 0 <= x -> x <= y -> y <= PI -> h y <= h x.
Proof.
  intros H0 Hxy Hy.
  apply (antitone_from_deriv h (fun c => exp (c * c / 2) * (c * cos c - sin c)) x y); [lra| |].
  - intros c Hc. unfold h. auto_derive; [exact I | unfold Rdiv; field].
  - intros c Hc. assert (c * cos c - sin c <= 0) by (apply k_nonpos; lra).
    assert (0 < exp (c * c / 2)) by apply exp_pos. nra.
Qed.

Lemma h_zero : h 0 = 0.
Proof. unfold h. rewrite cos_0. replace (0 * 0 / 2) with 0 by field. rewrite exp_0. ring. Qed.

(* Phi is nondecreasing on [0, PI]. *)
Lemma Phi_mono (x y : R) : 0 <= x -> x <= y -> y <= PI -> Phi x <= Phi y.
Proof.
  intros H0 Hxy Hy.
  assert (H1 : h y <= h x) by (apply h_antitone; lra).
  assert (H2 : h x <= h 0) by (apply h_antitone; lra).
  rewrite h_zero in H2. unfold Phi. nra.
Qed.

(* Integrand of N'(sigma) is nonnegative on [0, PI]. *)
Lemma single_crossing (s t : R) :
  0 <= s <= PI -> 0 <= t <= PI -> 0 <= (Phi t - Phi s) * (t * t - s * s).
Proof.
  intros Hs Ht. destruct (Rle_lt_dec s t) as [Hst|Hst].
  - assert (Phi s <= Phi t) by (apply Phi_mono; lra).
    assert (0 <= t * t - s * s) by nra.
    apply Rmult_le_pos; lra.
  - assert (Phi t <= Phi s) by (apply Phi_mono; lra).
    assert (0 <= s * s - t * t) by nra.
    replace ((Phi t - Phi s) * (t * t - s * s)) with ((Phi s - Phi t) * (s * s - t * t)) by ring.
    apply Rmult_le_pos; lra.
Qed.

Lemma inv_sqrt3_bounds : 0 < / sqrt 3 /\ / sqrt 3 < 1 /\ / sqrt 3 * / sqrt 3 = / 3.
Proof.
  assert (H3 : sqrt 3 * sqrt 3 = 3) by (apply sqrt_sqrt; lra).
  assert (Hp : 0 < sqrt 3) by (apply sqrt_lt_R0; lra).
  repeat split.
  - now apply Rinv_0_lt_compat.
  - interval.
  - rewrite <- Rinv_mult. now rewrite H3.
Qed.

(* Lower bound of the integrand on tau in [1,2], uniformly in sigma in (0, 1/sqrt 3]. *)
Lemma pos_part_bound (s t : R) :
  0 <= s <= / sqrt 3 -> 1 <= t <= 2 ->
  2 / 3 * (Phi 1 - Phi (/ sqrt 3)) <= (Phi t - Phi s) * (t * t - s * s).
Proof.
  intros Hs Ht. destruct inv_sqrt3_bounds as [B1 [B2 B3]].
  assert (HPI : 3 < PI) by interval.
  assert (H1 : Phi 1 <= Phi t) by (apply Phi_mono; lra).
  assert (H2 : Phi s <= Phi (/ sqrt 3)) by (apply Phi_mono; lra).
  assert (H3 : Phi (/ sqrt 3) <= Phi 1) by (apply Phi_mono; lra).
  assert (H4 : s * s <= / 3) by (rewrite <- B3; nra).
  assert (H5 : 2 / 3 <= t * t - s * s) by nra.
  assert (H6 : 0 <= Phi 1 - Phi (/ sqrt 3)) by lra.
  assert (H7 : Phi 1 - Phi (/ sqrt 3) <= Phi t - Phi s) by lra.
  apply Rle_trans with ((t * t - s * s) * (Phi 1 - Phi (/ sqrt 3))).
  - apply Rmult_le_compat_r; lra.
  - rewrite (Rmult_comm (Phi t - Phi s)). apply Rmult_le_compat_l; lra.
Qed.

(* Lower bound of the integrand for tau > PI (indeed for every tau >= sigma). *)
Lemma neg_part_bound (s t : R) :
  0 <= s <= / sqrt 3 -> s <= t ->
  - Phi (/ sqrt 3) * (t * t) <= (Phi t - Phi s) * (t * t - s * s).
Proof.
  intros Hs Ht. destruct inv_sqrt3_bounds as [B1 [B2 B3]].
  assert (HPI : 3 < PI) by interval.
  assert (H2 : Phi s <= Phi (/ sqrt 3)) by (apply Phi_mono; lra).
  assert (H0 : 0 <= Phi t) by (unfold Phi; nra).
  assert (H1 : 0 <= Phi s) by (unfold Phi; nra).
  assert (H5 : 0 <= t * t - s * s) by nra.
  assert (H6 : t * t - s * s <= t * t) by nra.
  apply Rle_trans with (- Phi (/ sqrt 3) * (t * t - s * s)).
  - assert (0 <= Phi (/ sqrt 3)) by lra.
    replace (- Phi (/ sqrt 3) * (t * t)) with (- (Phi (/ sqrt 3) * (t * t))) by ring.
    replace (- Phi (/ sqrt 3) * (t * t - s * s)) with (- (Phi (/ sqrt 3) * (t * t - s * s))) by ring.
    apply Ropp_le_contravar. apply Rmult_le_compat_l; lra.
  - apply Rmult_le_compat_r; lra.
Qed.

(* Antiderivative used for the Gaussian tail: int_PI^oo t^3 exp(-3t^2/2) dt = (PI^2/3+2/9) exp(-3PI^2/2). *)
Lemma tail_antideriv (t : R) :
  is_derive (fun x => - (x * x / 3 + 2 / 9) * exp (- 3 * (x * x) / 2)) t
            (t * t * t * exp (- 3 * (t * t) / 2)).
Proof. auto_derive; [exact I | unfold Rdiv; field]. Qed.

(* Final numerical comparison of Step 4: positive part beats the tail. *)
Lemma tail_dominated :
  Phi (/ sqrt 3) * (exp 6 * ((PI / 3 + 2 / (9 * PI)) * exp (- 3 * (PI * PI) / 2)))
  < 2 / 3 * (Phi 1 - Phi (/ sqrt 3)).
Proof. unfold Phi, h. interval. Qed.

(* Closed form of the theorem, in the variable v = s^2:  F(s) = Fcl (s^2). *)
Definition Fcl (v : R) : R :=
  sqrt (2 * PI) * ( / 2 * / sqrt (3 - 2 * v) * (1 + exp (- 2 * v / (3 - 2 * v)))
                    - 2 * / sqrt (3 - v) * exp (- v / (2 * (3 - v)))
                    + / sqrt 3 ).

Lemma Fcl_zero : Fcl 0 = 0.
Proof.
  unfold Fcl. replace (3 - 2 * 0) with 3 by ring. replace (3 - 0) with 3 by ring.
  replace (- 2 * 0 / 3) with 0 by field. replace (- 0 / (2 * 3)) with 0 by field.
  rewrite exp_0. field. apply Rgt_not_eq. apply sqrt_lt_R0. lra.
Qed.

Ltac side v :=
  repeat split;
  try lra;
  try (apply Rgt_not_eq; apply sqrt_lt_R0; lra).

Lemma Fcl_ex_derive (v : R) : 0 <= v <= 1 -> ex_derive Fcl v.
Proof. intros Hv. unfold Fcl. auto_derive. side v. Qed.

Lemma Fcl_Derive_pos (v : R) : 1 / 50 <= v <= 1 -> 0 < Derive Fcl v.
Proof.
  intros Hv.
  erewrite is_derive_unique; [ | unfold Fcl; auto_derive; [side v | reflexivity] ].
  interval with (i_bisect v, i_taylor v, i_degree 12, i_prec 80, i_depth 30).
Qed.

(* The closed form is strictly increasing on [1/50, 1] (independent machine check of the theorem
   away from the degenerate point v = 0, where the derivative vanishes to third order). *)
Lemma Fcl_incr (a b : R) : 1 / 50 <= a -> a < b -> b <= 1 -> Fcl a < Fcl b.
Proof.
  intros Ha Hab Hb.
  destruct (MVT_cor2 Fcl (Derive Fcl) a b Hab) as [c [Hc1 Hc2]].
  - intros c Hc. apply is_derive_Reals. apply Derive_correct. apply Fcl_ex_derive. lra.
  - assert (0 < Derive Fcl c) by (apply Fcl_Derive_pos; lra). nra.
Qed.
