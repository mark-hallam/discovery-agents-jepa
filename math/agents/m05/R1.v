(* MAIN: g_factor rho_pos rho_antitone g_nonneg g_zero_iff g_upper_sharp g_lower rho_one slices_upper slices_lower rank_collapse_beats_rescaled *)
(* R1: deterministic core of the "dilution law" for population SIGReg on Gaussian embeddings.
   g v = S(u) / sqrt(2 pi) where v = u^T Sigma u is the variance of the projection <u,z>, z ~ N(0,Sigma).
   The Gaussian integral giving S(u) = sqrt(2 pi) * g(u^T Sigma u) and the average over the sphere are
   in the written proof (R1.md), not here. *)
From Coq Require Import Reals Lra Psatz List.
From Interval Require Import Tactic.
Local Open Scope R_scope.

Definition g (v : R) : R := / sqrt (2 * v + 1) - 2 / sqrt (v + 2) + / sqrt 3.

(* rational function of p = sqrt(2v+1), q = sqrt(v+2), s = sqrt 3 *)
Definition Rf (p q s : R) : R :=
  2 * s * (p + q + s) / (3 * p * q * (p + s) * (q + s) * (p + q)).

Definition rho (v : R) : R := Rf (sqrt (2 * v + 1)) (sqrt (v + 2)) (sqrt 3).

Lemma Rf_pos p q s : 0 < p -> 0 < q -> 0 < s -> 0 < Rf p q s.
Proof.
  intros Hp Hq Hs. unfold Rf.
  apply Rdiv_lt_0_compat.
  - apply Rmult_lt_0_compat; lra.
  - repeat apply Rmult_lt_0_compat; lra.
Qed.

(* Rf is non-increasing in its first argument *)
Lemma Rf_antitone_p p p' q s :
  0 < p -> p <= p' -> 0 < q -> 0 < s -> Rf p' q s <= Rf p q s.
Proof.
  intros Hp Hpp Hq Hs. unfold Rf.
  assert (Hp' : 0 < p') by lra.
  assert (D1 : 0 < 3 * p * q * (p + s) * (q + s) * (p + q))
    by (repeat apply Rmult_lt_0_compat; lra).
  assert (D2 : 0 < 3 * p' * q * (p' + s) * (q + s) * (p' + q))
    by (repeat apply Rmult_lt_0_compat; lra).
  apply Rmult_le_reg_r with (3 * p * q * (p + s) * (q + s) * (p + q)); [exact D1|].
  apply Rmult_le_reg_r with (3 * p' * q * (p' + s) * (q + s) * (p' + q)); [exact D2|].
  replace (2 * s * (p + q + s) / (3 * p * q * (p + s) * (q + s) * (p + q)) *
           (3 * p * q * (p + s) * (q + s) * (p + q)) *
           (3 * p' * q * (p' + s) * (q + s) * (p' + q)))
    with (2 * s * (p + q + s) * (3 * p' * q * (p' + s) * (q + s) * (p' + q)))
    by (field; lra).
  replace (2 * s * (p' + q + s) / (3 * p' * q * (p' + s) * (q + s) * (p' + q)) *
           (3 * p * q * (p + s) * (q + s) * (p + q)) *
           (3 * p' * q * (p' + s) * (q + s) * (p' + q)))
    with (2 * s * (p' + q + s) * (3 * p * q * (p + s) * (q + s) * (p + q)))
    by (field; lra).
  (* reduce to: (p'+q+s) * p * (p+s) * (p+q) <= (p+q+s) * p' * (p'+s) * (p'+q) *)
  assert (K : (p' + q + s) * (p * ((p + s) * (p + q))) <=
              (p + q + s) * (p' * ((p' + s) * (p' + q)))).
  { assert (E : (p + q + s) * (p' * ((p' + s) * (p' + q))) -
                (p' + q + s) * (p * ((p + s) * (p + q))) =
                (p' - p) * ( p' * p' * p + p' * p' * q + p' * p' * s + p' * (p * p) + 2 * (p' * p * q)
                             + 2 * (p' * p * s) + p' * (q * q) + 2 * (p' * q * s) + p' * (s * s)
                             + p * p * q + p * p * s + p * (q * q) + 2 * (p * q * s) + p * (s * s)
                             + q * q * s + q * (s * s) )) by ring.
    assert (0 <= (p' - p) * ( p' * p' * p + p' * p' * q + p' * p' * s + p' * (p * p) + 2 * (p' * p * q)
                             + 2 * (p' * p * s) + p' * (q * q) + 2 * (p' * q * s) + p' * (s * s)
                             + p * p * q + p * p * s + p * (q * q) + 2 * (p * q * s) + p * (s * s)
                             + q * q * s + q * (s * s) )).
    { apply Rmult_le_pos; [lra|].
      repeat apply Rplus_le_le_0_compat;
        apply Rlt_le; repeat apply Rmult_lt_0_compat; lra. }
    lra. }
  assert (C : 0 <= 2 * s * (3 * q * (q + s))).
  { apply Rlt_le. repeat apply Rmult_lt_0_compat; lra. }
  pose proof (Rmult_le_compat_l _ _ _ C K) as M.
  replace (2 * s * (p' + q + s) * (3 * p * q * (p + s) * (q + s) * (p + q)))
    with (2 * s * (3 * q * (q + s)) * ((p' + q + s) * (p * ((p + s) * (p + q))))) by ring.
  replace (2 * s * (p + q + s) * (3 * p' * q * (p' + s) * (q + s) * (p' + q)))
    with (2 * s * (3 * q * (q + s)) * ((p + q + s) * (p' * ((p' + s) * (p' + q))))) by ring.
  exact M.
Qed.

Lemma Rf_sym p q s : 0 < p -> 0 < q -> 0 < s -> Rf p q s = Rf q p s.
Proof. intros Hp Hq Hs. unfold Rf. field. repeat split; lra. Qed.

Lemma Rf_antitone p p' q q' s :
  0 < p -> p <= p' -> 0 < q -> q <= q' -> 0 < s -> Rf p' q' s <= Rf p q s.
Proof.
  intros Hp Hpp Hq Hqq Hs.
  apply Rle_trans with (Rf p' q s).
  - rewrite (Rf_sym p' q') by lra. rewrite (Rf_sym p' q) by lra.
    apply Rf_antitone_p; lra.
  - apply Rf_antitone_p; lra.
Qed.

(* Exact factorisation: g(v) = rho(v) * (v-1)^2 for every v >= 0. *)
Theorem g_factor : forall v, 0 <= v -> g v = rho v * (v - 1) ^ 2.
Proof.
  intros v Hv. unfold g, rho, Rf.
  assert (Hp : 0 < sqrt (2 * v + 1)) by (apply sqrt_lt_R0; lra).
  assert (Hq : 0 < sqrt (v + 2)) by (apply sqrt_lt_R0; lra).
  assert (Hs : 0 < sqrt 3) by (apply sqrt_lt_R0; lra).
  assert (Ep : sqrt (2 * v + 1) * sqrt (2 * v + 1) = 2 * v + 1) by (apply sqrt_sqrt; lra).
  assert (Eq : sqrt (v + 2) * sqrt (v + 2) = v + 2) by (apply sqrt_sqrt; lra).
  assert (Es : sqrt 3 * sqrt 3 = 3) by (apply sqrt_sqrt; lra).
  set (p := sqrt (2 * v + 1)) in *.
  set (q := sqrt (v + 2)) in *.
  set (s := sqrt 3) in *.
  assert (Ev : v = q * q - 2) by lra.
  assert (Ep2 : p * p = 2 * (q * q) - 3) by lra.
  rewrite Ev. clear Ev Ep Eq Hv.
  assert (D : 0 < 3 * p * q * (p + s) * (q + s) * (p + q))
    by (repeat apply Rmult_lt_0_compat; lra).
  apply Rmult_eq_reg_r with (3 * p * q * (p + s) * (q + s) * (p + q)); [|lra].
  replace ((/ p - 2 / q + / s) * (3 * p * q * (p + s) * (q + s) * (p + q)))
    with (3 * (q * s - 2 * p * s + p * q) * ((p + s) * (q + s) * (p + q)) / s)
    by (field; repeat split; lra).
  replace (2 * s * (p + q + s) / (3 * p * q * (p + s) * (q + s) * (p + q)) *
           (q * q - 2 - 1) ^ 2 * (3 * p * q * (p + s) * (q + s) * (p + q)))
    with (2 * s * (p + q + s) * (q * q - 3) ^ 2)
    by (field; repeat split; lra).
  apply Rmult_eq_reg_r with s; [|lra].
  replace (3 * (q * s - 2 * p * s + p * q) * ((p + s) * (q + s) * (p + q)) / s * s)
    with (3 * (q * s - 2 * p * s + p * q) * ((p + s) * (q + s) * (p + q)))
    by (field; lra).
  (* polynomial identity modulo p^2 = 2 q^2 - 3 and s^2 = 3, with explicit cofactors *)
  assert (Z1 : p * p - 2 * (q * q) + 3 = 0) by lra.
  assert (Z2 : s * s - 3 = 0) by lra.
  assert (H : 3 * (q * s - 2 * p * s + p * q) * ((p + s) * (q + s) * (p + q))
              - 2 * s * (p + q + s) * (q * q - 3) ^ 2 * s
              = (3*p*q^2 - 3*p*q*s - 6*p*s^2 + 3*q^3 + 3*q^2*s - 6*q*s^2 - 6*s^3)
                  * (p * p - 2 * (q * q) + 3)
                + (-2*p*q^4 + 3*p*q^2 - 3*p*q*s - 2*q^5 - 2*q^4*s + 3*q^3 + 3*q^2*s)
                  * (s * s - 3)) by ring.
  rewrite Z1, Z2 in H. lra.
Qed.

Theorem rho_pos : forall v, 0 <= v -> 0 < rho v.
Proof.
  intros v Hv. unfold rho. apply Rf_pos; apply sqrt_lt_R0; lra.
Qed.

(* rho is non-increasing on [0, +oo) *)
Theorem rho_antitone : forall v w, 0 <= v -> v <= w -> rho w <= rho v.
Proof.
  intros v w Hv Hvw. unfold rho.
  apply Rf_antitone.
  - apply sqrt_lt_R0; lra.
  - apply sqrt_le_1; lra.
  - apply sqrt_lt_R0; lra.
  - apply sqrt_le_1; lra.
  - apply sqrt_lt_R0; lra.
Qed.

Theorem g_nonneg : forall v, 0 <= v -> 0 <= g v.
Proof.
  intros v Hv. rewrite g_factor by exact Hv.
  apply Rmult_le_pos; [apply Rlt_le, rho_pos; exact Hv | apply pow2_ge_0].
Qed.

Theorem g_zero_iff : forall v, 0 <= v -> (g v = 0 <-> v = 1).
Proof.
  intros v Hv. rewrite g_factor by exact Hv. split.
  - intros H. apply Rmult_integral in H. destruct H as [H|H].
    + pose proof (rho_pos v Hv). lra.
    + assert (Hx : (v - 1) * (v - 1) = 0) by (rewrite <- H; ring).
      apply Rmult_integral in Hx. lra.
  - intros ->. ring.
Qed.

(* Sharp global quadratic upper bound: the constant g 0 = 1 - sqrt 2 + 1/sqrt 3 is attained at v = 0. *)
Theorem g_upper_sharp : forall v, 0 <= v -> g v <= g 0 * (v - 1) ^ 2.
Proof.
  intros v Hv.
  rewrite (g_factor v Hv).
  assert (E0 : g 0 = rho 0) by (rewrite (g_factor 0) by lra; ring).
  rewrite E0.
  apply Rmult_le_compat_r; [apply pow2_ge_0|].
  apply rho_antitone; lra.
Qed.

(* Matching lower bound on a bounded range [0, V]. *)
Theorem g_lower : forall v V, 0 <= v -> v <= V -> rho V * (v - 1) ^ 2 <= g v.
Proof.
  intros v V Hv HV.
  rewrite (g_factor v Hv).
  apply Rmult_le_compat_r; [apply pow2_ge_0|].
  apply rho_antitone; lra.
Qed.

(* Local curvature constant at the Gaussian target v = 1. *)
Theorem rho_one : rho 1 = / (12 * sqrt 3).
Proof.
  unfold rho, Rf.
  replace (2 * 1 + 1) with 3 by ring. replace (1 + 2) with 3 by ring.
  assert (Hs : 0 < sqrt 3) by (apply sqrt_lt_R0; lra).
  assert (Es : sqrt 3 * sqrt 3 = 3) by (apply sqrt_sqrt; lra).
  set (s := sqrt 3) in *.
  apply Rmult_eq_reg_r with (12 * s); [|lra].
  replace (/ (12 * s) * (12 * s)) with 1 by (field; lra).
  replace (2 * s * (s + s + s) / (3 * s * s * (s + s) * (s + s) * (s + s)) * (12 * s))
    with (3 / (s * s)) by (field; lra).
  rewrite Es. field.
Qed.

(* Finite-slice version of the sandwich: for ANY finite list l of projected variances v_k = u_k^T Sigma u_k
   (one per sampled direction u_k), sum_k g(v_k) is sandwiched by sum_k (v_k - 1)^2.
   Dividing by the number of slices gives the bound for the slice average; the population statement
   in R1.md is the same inequality integrated over the uniform measure on the sphere. *)
Fixpoint lsum (f : R -> R) (l : list R) : R :=
  match l with nil => 0 | x :: t => f x + lsum f t end.

Theorem slices_upper : forall l : list R,
  Forall (fun v => 0 <= v) l ->
  lsum g l <= g 0 * lsum (fun v => (v - 1) ^ 2) l.
Proof.
  induction l as [|x t IH]; intros H; simpl.
  - lra.
  - inversion H as [|? ? Hx Ht]; subst.
    pose proof (g_upper_sharp x Hx). pose proof (IH Ht). simpl in *. lra.
Qed.

Theorem slices_lower : forall (l : list R) (V : R),
  Forall (fun v => 0 <= v <= V) l ->
  rho V * lsum (fun v => (v - 1) ^ 2) l <= lsum g l.
Proof.
  induction l as [|x t IH]; intros V H; simpl.
  - lra.
  - inversion H as [|? ? Hx Ht]; subst. destruct Hx as [Hx0 HxV].
    pose proof (g_lower x V Hx0 HxV). pose proof (IH V Ht). simpl in *. lra.
Qed.

(* Ranking reversal, deterministic core.  For a rank-r, variance-compensated Gaussian embedding in R^d
   (Sigma = (d/r) * projector of rank r) the written proof gives
       SIGReg_pop / sqrt(2 pi) <= g 0 * M   with   M = 2 (d - r) / (r (d + 2)),
   while the full-rank isotropic embedding rescaled by sqrt 2 has SIGReg_pop / sqrt(2 pi) = g 2 exactly.
   Here: the first is strictly below the second for every 14 <= r <= d (d, r real numbers). *)
Theorem rank_collapse_beats_rescaled :
  forall d r : R, 14 <= r -> r <= d -> g 0 * (2 * (d - r) / (r * (d + 2))) < g 2.
Proof.
  intros d r Hr Hd.
  assert (G0 : 0 < g 0 < 1632 / 10000).
  { unfold g. split; interval. }
  assert (G2 : 2456 / 100000 < g 2).
  { unfold g. interval. }
  assert (HM : 0 <= 2 * (d - r) / (r * (d + 2)) <= 2 / 14).
  { assert (Hrd : 0 < r * (d + 2)) by (apply Rmult_lt_0_compat; lra).
    split.
    - apply Rmult_le_pos; [lra | apply Rlt_le, Rinv_0_lt_compat; exact Hrd].
    - apply Rmult_le_reg_r with (r * (d + 2)); [exact Hrd|].
      replace (2 * (d - r) / (r * (d + 2)) * (r * (d + 2))) with (2 * (d - r)) by (field; lra).
      nra. }
  apply Rle_lt_trans with (1632 / 10000 * (2 / 14)); [|lra].
  apply Rmult_le_compat; lra.
Qed.
