(* MAIN: support_line half_scale Sn_collapsed tangent_finite collapse_threshold_finite gauss_convex_01 gauss_slope_pos *)
(* Deterministic core of R1 (agent m34): the "tangent at collapse" inequality for the
   population SIGReg / Epps-Pulley functional, for every finitely supported zero-mean law,
   and the resulting collapse threshold.  Reals only (no mathcomp). *)
From Coq Require Import Reals Lra Psatz List.
From Interval Require Import Tactic.
Import ListNotations.
Local Open Scope R_scope.

(* A finitely supported law on R: a list of (probability, atom). E l f = sum_i p_i f(z_i). *)
Fixpoint E (l : list (R * R)) (f : R -> R) : R :=
  match l with
  | nil => 0
  | a :: t => fst a * f (snd a) + E t f
  end.

Definition nonneg (l : list (R * R)) : Prop := forall a, In a l -> 0 <= fst a.

Lemma E_le l f g : nonneg l -> (forall z, f z <= g z) -> E l f <= E l g.
Proof.
  induction l as [|a t IH]; intros Hn Hfg; simpl; [lra|].
  assert (0 <= fst a) by (apply Hn; left; reflexivity).
  assert (E t f <= E t g) by (apply IH; [intros b Hb; apply Hn; right; exact Hb | exact Hfg]).
  pose proof (Hfg (snd a)). nra.
Qed.

Lemma E_ext l f g : (forall z, f z = g z) -> E l f = E l g.
Proof. intros H; induction l as [|a t IH]; simpl; [reflexivity| rewrite IH, H; reflexivity]. Qed.

Lemma E_lin3 l f g h a b c d :
  E l (fun z => a * f z + b * g z + c * h z + d) =
  a * E l f + b * E l g + c * E l h + d * E l (fun _ => 1).
Proof. induction l as [|x t IH]; simpl; [ring | rewrite IH; ring]. Qed.

Lemma exp_ge (x : R) : 1 + x <= exp x.
Proof.
  destruct (Req_dec x 0) as [->|Hx]; [rewrite exp_0; lra|].
  left; apply exp_ineq1; exact Hx.
Qed.

Lemma sqrt2_facts : 0 <= sqrt 2 /\ sqrt 2 * sqrt 2 = 2 /\ sqrt 2 <= 2.
Proof.
  assert (H0 : 0 <= sqrt 2) by apply sqrt_pos.
  assert (H1 : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  repeat split; try assumption.
  destruct (Rle_lt_dec (sqrt 2) 2) as [H|H]; [exact H|]. exfalso.
  assert (2 * 2 < sqrt 2 * sqrt 2) by (apply Rmult_le_0_lt_compat; lra). lra.
Qed.

(* Step 1 (supporting line; this is the pointwise form of Jensen's inequality used in the proof). *)
Lemma support_line (a y : R) :
  exp (- a ^ 2 / 2) * (1 + a * y) - y ^ 2 / 2 <= exp (- (a - y) ^ 2 / 2).
Proof.
  replace (- (a - y) ^ 2 / 2) with (- a ^ 2 / 2 + (a * y - y ^ 2 / 2)) by field.
  rewrite exp_plus.
  pose proof (exp_ge (a * y - y ^ 2 / 2)) as H1.
  assert (H2 : 0 < exp (- a ^ 2 / 2)) by apply exp_pos.
  assert (H3 : exp (- a ^ 2 / 2) <= 1).
  { rewrite <- exp_0. destruct (Req_dec a 0) as [->|Ha].
    - right; f_equal; field.
    - left; apply exp_increasing. pose proof (Rle_0_sqr a) as Hsq; unfold Rsqr in Hsq. assert (0 < a * a) by (destruct Hsq as [Hs|Hs]; [exact Hs | exfalso; apply Ha; symmetry in Hs; apply Rmult_integral in Hs; tauto]). lra. }
  assert (H4 : 0 <= y ^ 2) by (pose proof (Rle_0_sqr y) as Hy; unfold Rsqr in Hy; lra).
  assert (H5 : 0 <= (1 - exp (- a ^ 2 / 2)) * (y ^ 2 / 2)) by (apply Rmult_le_pos; lra).
  assert (H6 : exp (- a ^ 2 / 2) * (1 + (a * y - y ^ 2 / 2)) <= exp (- a ^ 2 / 2) * exp (a * y - y ^ 2 / 2)) by (apply Rmult_le_compat_l; lra).
  lra.
Qed.

(* Step 2: H(2x) >= sqrt2 * H(x) for H(x) = exp(-x) - 1 + x, at x = a^2/4. *)
Lemma half_scale (a : R) :
  sqrt 2 * exp (- a ^ 2 / 4) + 1 - sqrt 2 - (1 / 2 - sqrt 2 / 4) * a ^ 2 <= exp (- a ^ 2 / 2).
Proof.
  replace (- a ^ 2 / 2) with (- a ^ 2 / 4 + - a ^ 2 / 4) by field.
  rewrite exp_plus.
  pose proof (exp_ge (- a ^ 2 / 4)) as H1.
  remember (exp (- a ^ 2 / 4)) as e eqn:He. clear He.
  destruct sqrt2_facts as (S0 & S1 & S2).
  assert (Hh : 0 <= e - 1 + a ^ 2 / 4) by lra.
  pose proof (Rle_0_sqr (e - 1)) as Hq. unfold Rsqr in Hq.
  assert (Hp : 0 <= (2 - sqrt 2) * (e - 1 + a ^ 2 / 4)) by (apply Rmult_le_pos; lra).
  nra.
Qed.

(* Normalised population SIGReg of a finitely supported law:
   S(P)/sqrt(2 pi) = E exp(-(Z-Z')^2/2) - sqrt2 * E exp(-Z^2/4) + 1/sqrt3  (Z, Z' iid ~ P). *)
Definition Sn (l : list (R * R)) : R :=
  E l (fun zi => E l (fun zj => exp (- (zi - zj) ^ 2 / 2)))
  - sqrt 2 * E l (fun z => exp (- z ^ 2 / 4)) + 1 / sqrt 3.

(* Value at the collapsed law (point mass at 0) and the slope constant c0/sqrt(2 pi). *)
Definition Sn0 : R := 1 - sqrt 2 + 1 / sqrt 3.
Definition cn : R := 1 - sqrt 2 / 4.

Lemma Sn_collapsed : Sn [(1, 0)] = Sn0.
Proof.
  unfold Sn, Sn0, E, fst, snd.
  replace (- (0 - 0) ^ 2 / 2) with 0 by field.
  replace (- 0 ^ 2 / 4) with 0 by field.
  rewrite exp_0. ring.
Qed.

(* Main inequality: for every finitely supported zero-mean law,
   S(P) >= S(delta_0) - c0 * Var(P)   (both sides divided by sqrt(2 pi)). *)
Theorem tangent_finite (l : list (R * R)) :
  nonneg l -> E l (fun _ => 1) = 1 -> E l (fun z => z) = 0 ->
  Sn0 - cn * E l (fun z => z ^ 2) <= Sn l.
Proof.
  intros Hn H1 Hm. unfold Sn, Sn0, cn.
  set (m2 := E l (fun z => z ^ 2)).
  destruct sqrt2_facts as (S0 & S1 & S2).
  (* inner sums *)
  assert (Hin : forall zi,
    sqrt 2 * exp (- zi ^ 2 / 4) + (- (1 / 2 - sqrt 2 / 4)) * zi ^ 2 + 0 * 0 + (1 - sqrt 2 - m2 / 2)
    <= E l (fun zj => exp (- (zi - zj) ^ 2 / 2))).
  { intros zi.
    apply Rle_trans with (E l (fun zj => (exp (- zi ^ 2 / 2) * zi) * zj + (- / 2) * zj ^ 2 + 0 * 0 + exp (- zi ^ 2 / 2))).
    - rewrite (E_lin3 l (fun z => z) (fun z => z ^ 2) (fun _ => 0)).
      rewrite Hm, H1. fold m2.
      pose proof (half_scale zi). lra.
    - apply E_le; [exact Hn|]. intros zj.
      pose proof (support_line zi zj). lra. }
  assert (Hout : E l (fun zi => sqrt 2 * exp (- zi ^ 2 / 4) + (- (1 / 2 - sqrt 2 / 4)) * zi ^ 2 + 0 * 0 + (1 - sqrt 2 - m2 / 2))
                 <= E l (fun zi => E l (fun zj => exp (- (zi - zj) ^ 2 / 2)))).
  { apply E_le; [exact Hn | exact Hin]. }
  rewrite (E_lin3 l (fun z => exp (- z ^ 2 / 4)) (fun z => z ^ 2) (fun _ => 0)) in Hout.
  rewrite H1 in Hout. fold m2 in Hout.
  lra.
Qed.

(* Collapse threshold (deterministic core of Theorem (a)), everything divided by sqrt(2 pi):
   if the prediction error is at least kappa * Var and (1-lam) kappa >= lam * cn, then the
   LeJEPA objective of the embedding law l is at least that of the collapsed embedding, with
   the explicit margin ((1-lam) kappa - lam cn) * Var. *)
Theorem collapse_threshold_finite (l : list (R * R)) (lam kappa pred : R) :
  nonneg l -> E l (fun _ => 1) = 1 -> E l (fun z => z) = 0 ->
  0 <= lam <= 1 ->
  kappa * E l (fun z => z ^ 2) <= pred ->
  lam * Sn0 + ((1 - lam) * kappa - lam * cn) * E l (fun z => z ^ 2)
    <= (1 - lam) * pred + lam * Sn l.
Proof.
  intros Hn H1 Hm Hl Hp.
  pose proof (tangent_finite l Hn H1 Hm) as HT.
  nra.
Qed.

(* Two elementary facts used in part (c) (Gaussian world).  With
   s(v) = sqrt(2 pi) * (1/sqrt(2v+1) - 2/sqrt(v+2) + 1/sqrt 3) one has
   s'(v)  = sqrt(2 pi) * (1/sqrt(v+2)^3 - 1/sqrt(2v+1)^3),
   s''(v) = sqrt(2 pi) * (3/sqrt(2v+1)^5 - (3/2)/sqrt(v+2)^5)
   (the differentiation itself is left to the written proof). *)
Lemma gauss_convex_01 (v : R) : 0 <= v <= 1 ->
  0 < 3 / sqrt (2 * v + 1) ^ 5 - (3 / 2) / sqrt (v + 2) ^ 5.
Proof. intros H. interval with (i_bisect v). Qed.

Lemma gauss_slope_pos (v : R) : 1 < v ->
  0 < 1 / sqrt (v + 2) ^ 3 - 1 / sqrt (2 * v + 1) ^ 3.
Proof.
  intros H.
  assert (Ha : 0 < sqrt (v + 2)) by (apply sqrt_lt_R0; lra).
  assert (Hb : sqrt (v + 2) < sqrt (2 * v + 1)) by (apply sqrt_lt_1; lra).
  assert (Hc : sqrt (v + 2) ^ 3 < sqrt (2 * v + 1) ^ 3).
  { simpl. rewrite !Rmult_1_r.
    assert (sqrt (v + 2) * sqrt (v + 2) < sqrt (2 * v + 1) * sqrt (2 * v + 1))
      by (apply Rmult_le_0_lt_compat; lra).
    apply Rmult_le_0_lt_compat; try lra.
    apply Rmult_le_pos; lra. }
  assert (Hd : 0 < sqrt (v + 2) ^ 3) by (apply pow_lt; exact Ha).
  assert (He : / sqrt (2 * v + 1) ^ 3 < / sqrt (v + 2) ^ 3)
    by (apply Rinv_lt_contravar; [apply Rmult_lt_0_compat; lra | exact Hc]).
  unfold Rdiv. lra.
Qed.
