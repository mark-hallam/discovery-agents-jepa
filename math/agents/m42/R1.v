(* MAIN: slice_expand slice_decomposition slice_floor slice_floor_value slice_equality slice_floor_pos moment_cauchy_schwarz optimal_scale half_step_kernel *)
(* Deterministic core of R1 (exact floor of population SIGReg on a k-dimensional subspace).

   After the change of variables s = r t, the population SIGReg integrand at one
   frequency s and one in-subspace direction is
        F(psi) = sum_i  c_i * G_i * |psi - G_i|^2 ,
   where i runs over the possible values r_i of the length of the projected slice
   direction, c_i = (probability of r_i) / r_i > 0, G_i = exp(-s^2/(2 r_i^2)) > 0 and
   psi = p + i q is the value of the characteristic function of the embedding.
   Here the mixing law of r is a finite list (the written proof uses the Beta law and
   an expectation instead of a finite sum; the algebra is identical).

   sA, sB, sC are the three moments A = sum c G, B = sum c G^2, C = sum c G^3. *)
Require Import Reals List Lra Psatz.
Import ListNotations.
Open Scope R_scope.

Fixpoint sA (l : list (R * R)) : R :=
  match l with [] => 0 | (c, g) :: t => c * g + sA t end.
Fixpoint sB (l : list (R * R)) : R :=
  match l with [] => 0 | (c, g) :: t => c * g ^ 2 + sB t end.
Fixpoint sC (l : list (R * R)) : R :=
  match l with [] => 0 | (c, g) :: t => c * g ^ 3 + sC t end.

(* the slice loss: sum_i c_i G_i ((p - G_i)^2 + q^2) *)
Fixpoint F (l : list (R * R)) (p q : R) : R :=
  match l with
  | [] => 0
  | (c, g) :: t => c * g * ((p - g) ^ 2 + q ^ 2) + F t p q
  end.

Definition positive (l : list (R * R)) : Prop :=
  Forall (fun cg => 0 < fst cg /\ 0 < snd cg) l.

(* the pointwise optimal value of the characteristic function *)
Definition phistar (l : list (R * R)) : R := sB l / sA l.

Theorem slice_expand : forall l p q,
  F l p q = sA l * (p ^ 2 + q ^ 2) - 2 * sB l * p + sC l.
Proof.
  induction l as [| [c g] t IH]; intros p q; simpl.
  - ring.
  - rewrite IH. ring.
Qed.

Lemma sA_nonneg : forall l, positive l -> 0 <= sA l.
Proof.
  induction l as [| [c g] t IH]; intros H; simpl.
  - lra.
  - inversion H as [| x l' Hx Ht]; subst. simpl in Hx. destruct Hx as [Hc Hg].
    specialize (IH Ht). nra.
Qed.

Lemma sA_pos : forall l, l <> [] -> positive l -> 0 < sA l.
Proof.
  intros l Hne H. destruct l as [| [c g] t]; [contradiction |].
  simpl. inversion H as [| x l' Hx Ht]; subst. simpl in Hx. destruct Hx as [Hc Hg].
  pose proof (sA_nonneg t Ht). nra.
Qed.

(* Exact decomposition: loss = A * |psi - phistar|^2 + (loss at phistar). *)
Theorem slice_decomposition : forall l p q,
  l <> [] -> positive l ->
  F l p q = sA l * ((p - phistar l) ^ 2 + q ^ 2) + F l (phistar l) 0.
Proof.
  intros l p q Hne H. pose proof (sA_pos l Hne H) as HA.
  rewrite !slice_expand. unfold phistar. field. lra.
Qed.

(* The floor: no value of the characteristic function beats phistar. *)
Theorem slice_floor : forall l p q,
  l <> [] -> positive l -> F l (phistar l) 0 <= F l p q.
Proof.
  intros l p q Hne H. pose proof (sA_pos l Hne H) as HA.
  rewrite (slice_decomposition l p q Hne H).
  pose proof (pow2_ge_0 (p - phistar l)). pose proof (pow2_ge_0 q).
  assert (0 <= sA l * ((p - phistar l) ^ 2 + q ^ 2)) by (apply Rmult_le_pos; lra). lra.
Qed.

(* The floor equals C - B^2 / A. *)
Theorem slice_floor_value : forall l,
  l <> [] -> positive l -> F l (phistar l) 0 = sC l - sB l ^ 2 / sA l.
Proof.
  intros l Hne H. pose proof (sA_pos l Hne H) as HA.
  rewrite slice_expand. unfold phistar. field. lra.
Qed.

(* The floor is attained only at psi = phistar. *)
Theorem slice_equality : forall l p q,
  l <> [] -> positive l ->
  (F l p q = F l (phistar l) 0 <-> p = phistar l /\ q = 0).
Proof.
  intros l p q Hne H. pose proof (sA_pos l Hne H) as HA. split.
  - intros E. rewrite (slice_decomposition l p q Hne H) in E.
    assert (E0 : sA l * ((p - phistar l) ^ 2 + q ^ 2) = 0) by lra.
    assert (E1 : (p - phistar l) ^ 2 + q ^ 2 = 0).
    { apply Rmult_integral in E0. destruct E0; lra. }
    pose proof (pow2_ge_0 (p - phistar l)) as S1. pose proof (pow2_ge_0 q) as S2.
    assert (Z1 : (p - phistar l) ^ 2 = 0) by lra. assert (Z2 : q ^ 2 = 0) by lra.
    split.
    + assert (p - phistar l = 0) by (apply Rsqr_0_uniq; unfold Rsqr; simpl in Z1; lra). lra.
    + apply Rsqr_0_uniq; unfold Rsqr; simpl in Z2; lra.
  - intros [-> ->]. reflexivity.
Qed.

Lemma F_nonneg : forall l p q, positive l -> 0 <= F l p q.
Proof.
  induction l as [| [c g] t IH]; intros p q H; simpl.
  - lra.
  - inversion H as [| x l' Hx Ht]; subst. simpl in Hx. destruct Hx as [Hc Hg].
    specialize (IH p q Ht).
    pose proof (pow2_ge_0 (p - g)). pose proof (pow2_ge_0 q).
    assert (0 <= c * g) by (apply Rmult_le_pos; lra).
    assert (0 <= c * g * ((p - g) ^ 2 + q ^ 2)) by (apply Rmult_le_pos; lra). lra.
Qed.

Lemma F_term : forall l c g p q, positive l -> In (c, g) l ->
  c * g * ((p - g) ^ 2 + q ^ 2) <= F l p q.
Proof.
  induction l as [| [c0 g0] t IH]; intros c g p q H Hin; simpl.
  - destruct Hin.
  - inversion H as [| x l' Hx Ht]; subst. simpl in Hx. destruct Hx as [Hc Hg].
    destruct Hin as [E | Hin].
    + inversion E; subst. pose proof (F_nonneg t p q Ht). lra.
    + specialize (IH c g p q Ht Hin).
      pose proof (pow2_ge_0 (p - g0)). pose proof (pow2_ge_0 q).
      assert (0 <= c0 * g0) by (apply Rmult_le_pos; lra).
      assert (0 <= c0 * g0 * ((p - g0) ^ 2 + q ^ 2)) by (apply Rmult_le_pos; lra). lra.
Qed.

(* Strict positivity of the floor as soon as two slice lengths give different G:
   a subspace of lower dimension always pays. *)
Theorem slice_floor_pos : forall l c1 g1 c2 g2,
  positive l -> In (c1, g1) l -> In (c2, g2) l -> g1 <> g2 ->
  0 < F l (phistar l) 0.
Proof.
  intros l c1 g1 c2 g2 H H1 H2 Hd.
  pose proof (F_term l c1 g1 (phistar l) 0 H H1) as T1.
  pose proof (F_term l c2 g2 (phistar l) 0 H H2) as T2.
  unfold positive in H. rewrite Forall_forall in H.
  destruct (H _ H1) as [Hc1 Hg1]. destruct (H _ H2) as [Hc2 Hg2]. simpl in *.
  assert (P1 : 0 < c1 * g1) by (apply Rmult_lt_0_compat; lra).
  assert (P2 : 0 < c2 * g2) by (apply Rmult_lt_0_compat; lra).
  destruct (Req_dec (phistar l) g1) as [E | N].
  - assert (Q : 0 < (phistar l - g2) ^ 2) by (simpl; rewrite Rmult_1_r; apply Rsqr_pos_lt; lra).
    assert (0 < c2 * g2 * ((phistar l - g2) ^ 2 + 0 ^ 2))
      by (apply Rmult_lt_0_compat; [lra | simpl; simpl in Q; lra]). lra.
  - assert (Q : 0 < (phistar l - g1) ^ 2) by (simpl; rewrite Rmult_1_r; apply Rsqr_pos_lt; lra).
    assert (0 < c1 * g1 * ((phistar l - g1) ^ 2 + 0 ^ 2))
      by (apply Rmult_lt_0_compat; [lra | simpl; simpl in Q; lra]). lra.
Qed.

(* Cauchy-Schwarz for the three moments, B^2 <= A C. *)
Theorem moment_cauchy_schwarz : forall l,
  positive l -> sB l ^ 2 <= sA l * sC l.
Proof.
  intros l H. destruct l as [| x t] eqn:E.
  - simpl. lra.
  - rewrite <- E in *. assert (Hne : l <> []) by (rewrite E; discriminate).
    pose proof (sA_pos l Hne H) as HA.
    pose proof (F_nonneg l (phistar l) 0 H) as Hn.
    rewrite (slice_floor_value l Hne H) in Hn.
    assert (Hq : sB l ^ 2 / sA l <= sC l) by lra.
    assert (Hm : sB l ^ 2 / sA l * sA l <= sC l * sA l) by (apply Rmult_le_compat_r; lra).
    replace (sB l ^ 2 / sA l * sA l) with (sB l ^ 2) in Hm by (field; lra). lra.
Qed.

(* Second moment of the optimal law: E[1/R'] for R' ~ Beta(a', b) is (a'+b-1)/(a'-1);
   with a' = (k-1)/2 and b = (d-k)/2 this is (d-3)/(k-3). *)
Theorem optimal_scale : forall k d : R, k <> 3 ->
  ((k - 1) / 2 + (d - k) / 2 - 1) / ((k - 1) / 2 - 1) = (d - 3) / (k - 3).
Proof. intros k d H. field; repeat split; intro; lra. Qed.

(* The algebraic identity behind the half-step of self-decomposability:
   (t+y)/(t+2y) is the Laplace transform of (1/2) delta_0 + (1/2) Exp(rate t/2). *)
Theorem half_step_kernel : forall t y : R, 0 < t -> 0 <= y ->
  (t + y) / (t + 2 * y) = 1 / 2 + 1 / 2 * ((t / 2) / (t / 2 + y)).
Proof. intros t y Ht Hy. field; repeat split; intro; lra. Qed.
