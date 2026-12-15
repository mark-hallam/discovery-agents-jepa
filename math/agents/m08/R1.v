(* MAIN: mixture_decomposition mixture_lower_bound mixture_equality_iff floor_nonneg floor_pos two_point_floor_pos gaussian_case cm_kernel thorin_increment_derivative cov_factor *)
(* Deterministic core of R1 (SIGReg on a k-dimensional world).
   The expectation over the random radius r = |P_V u| is replaced by a finite
   weighted family: entry (w, p) stands for
       w = (probability of r) * r^-1 * exp(-s^2/(2 r^2))  > 0   and
       p = exp(-s^2/(2 r^2)),
   and x + i y stands for the value Phi(s w) of the characteristic function. *)
From Coq Require Import Reals Lra Psatz List.
Import ListNotations.
Local Open Scope R_scope.

Fixpoint sw (l : list (R * R)) : R :=
  match l with nil => 0 | (w, p) :: t => w + sw t end.
Fixpoint swp (l : list (R * R)) : R :=
  match l with nil => 0 | (w, p) :: t => w * p + swp t end.
Fixpoint swpp (l : list (R * R)) : R :=
  match l with nil => 0 | (w, p) :: t => w * p * p + swpp t end.
(* sum_i w_i * |(x + i y) - p_i|^2 *)
Fixpoint obj (l : list (R * R)) (x y : R) : R :=
  match l with
  | nil => 0
  | (w, p) :: t => w * ((x - p) * (x - p) + y * y) + obj t x y
  end.

Definition pos_weights (l : list (R * R)) : Prop :=
  Forall (fun wp => 0 < fst wp) l.

Lemma sq2_nonneg (a b : R) : 0 <= a * a + b * b.
Proof.
  pose proof (Rle_0_sqr a). pose proof (Rle_0_sqr b). unfold Rsqr in *. lra.
Qed.

Lemma obj_expand (l : list (R * R)) (x y : R) :
  obj l x y = sw l * (x * x + y * y) - 2 * swp l * x + swpp l.
Proof.
  induction l as [|[w p] t IH]; simpl; [ring | rewrite IH; ring].
Qed.

Lemma sw_pos (l : list (R * R)) : l <> nil -> pos_weights l -> 0 < sw l.
Proof.
  intros Hne H. induction H as [|[w p] t Hw Ht IH]; [contradiction|].
  simpl in *. destruct t as [|q t'].
  - simpl. lra.
  - assert (0 < sw (q :: t')) by (apply IH; discriminate). lra.
Qed.

Lemma obj_nonneg (l : list (R * R)) (x y : R) : pos_weights l -> 0 <= obj l x y.
Proof.
  intros H. induction H as [|[w p] t Hw Ht IH].
  - simpl. apply Rle_refl.
  - simpl in *.
    pose proof (sq2_nonneg (x - p) y) as HQ.
    pose proof (Rmult_le_pos _ _ (Rlt_le _ _ Hw) HQ). lra.
Qed.

(* Pointwise completion of the square: the weighted mean swp/sw is the optimum,
   and the remainder is the floor swpp - swp^2/sw. *)
Theorem mixture_decomposition (l : list (R * R)) (x y : R) :
  0 < sw l ->
  obj l x y =
    sw l * ((x - swp l / sw l) * (x - swp l / sw l) + y * y)
    + (swpp l - swp l * swp l / sw l).
Proof.
  intros H. rewrite obj_expand. field. lra.
Qed.

Theorem mixture_lower_bound (l : list (R * R)) (x y : R) :
  l <> nil -> pos_weights l ->
  swpp l - swp l * swp l / sw l <= obj l x y.
Proof.
  intros Hne Hp. pose proof (sw_pos l Hne Hp) as H.
  rewrite (mixture_decomposition l x y H).
  pose proof (sq2_nonneg (x - swp l / sw l) y) as HQ.
  pose proof (Rmult_le_pos _ _ (Rlt_le _ _ H) HQ). lra.
Qed.

Theorem mixture_equality_iff (l : list (R * R)) (x y : R) :
  l <> nil -> pos_weights l ->
  (obj l x y = swpp l - swp l * swp l / sw l <-> x = swp l / sw l /\ y = 0).
Proof.
  intros Hne Hp. pose proof (sw_pos l Hne Hp) as H.
  rewrite (mixture_decomposition l x y H). split.
  - intros E.
    assert (E0 : sw l * ((x - swp l / sw l) * (x - swp l / sw l) + y * y) = 0) by lra.
    apply Rmult_integral in E0. destruct E0 as [E0|E0]; [lra|].
    pose proof (sq2_nonneg (x - swp l / sw l) 0) as A.
    pose proof (sq2_nonneg y 0) as B.
    assert (A0 : (x - swp l / sw l) * (x - swp l / sw l) = 0) by lra.
    assert (B0 : y * y = 0) by lra.
    apply Rmult_integral in A0. apply Rmult_integral in B0.
    split; [destruct A0; lra | destruct B0; lra].
  - intros [-> ->]. ring.
Qed.

(* The floor is nonnegative (Cauchy-Schwarz), ... *)
Theorem floor_nonneg (l : list (R * R)) :
  l <> nil -> pos_weights l -> 0 <= swpp l - swp l * swp l / sw l.
Proof.
  intros Hne Hp. pose proof (sw_pos l Hne Hp) as H.
  pose proof (mixture_decomposition l (swp l / sw l) 0 H) as E.
  pose proof (obj_nonneg l (swp l / sw l) 0 Hp) as N.
  replace (sw l * ((swp l / sw l - swp l / sw l) * (swp l / sw l - swp l / sw l) + 0 * 0))
    with 0 in E by ring.
  lra.
Qed.

Lemma obj_pos_of_In (l : list (R * R)) (x y w p : R) :
  pos_weights l -> In (w, p) l -> x <> p -> 0 < obj l x y.
Proof.
  intros Hp. induction Hp as [|[w' p'] t Hw Ht IH]; simpl; [contradiction|].
  intros [E|Hin] Hx.
  - inversion E; subst. simpl in Hw.
    pose proof (obj_nonneg t x y Ht).
    assert (HQ1 : 0 < (x - p) * (x - p)) by (apply Rsqr_pos_lt; lra).
    pose proof (sq2_nonneg y 0) as HQ2.
    assert (HQ : 0 < (x - p) * (x - p) + y * y) by lra.
    pose proof (Rmult_lt_0_compat _ _ Hw HQ). lra.
  - specialize (IH Hin Hx). simpl in Hw.
    pose proof (sq2_nonneg (x - p') y) as HQ.
    pose proof (Rmult_le_pos _ _ (Rlt_le _ _ Hw) HQ). lra.
Qed.

(* ... and strictly positive as soon as two radii give different Gaussian values:
   a rank-deficient world (r not constant) cannot reach SIGReg = 0. *)
Theorem floor_pos (l : list (R * R)) (w1 p1 w2 p2 : R) :
  pos_weights l -> In (w1, p1) l -> In (w2, p2) l -> p1 <> p2 ->
  0 < swpp l - swp l * swp l / sw l.
Proof.
  intros Hp H1 H2 Hd.
  assert (Hne : l <> nil) by (intro E; subst; contradiction).
  pose proof (sw_pos l Hne Hp) as H.
  pose proof (mixture_decomposition l (swp l / sw l) 0 H) as E.
  replace (sw l * ((swp l / sw l - swp l / sw l) * (swp l / sw l - swp l / sw l) + 0 * 0))
    with 0 in E by ring.
  destruct (Req_dec (swp l / sw l) p1) as [E1|N1].
  - assert (N2 : swp l / sw l <> p2) by lra.
    pose proof (obj_pos_of_In l _ 0 w2 p2 Hp H2 N2). lra.
  - pose proof (obj_pos_of_In l _ 0 w1 p1 Hp H1 N1). lra.
Qed.

(* Closed form of the floor for two radii. *)
Theorem two_point_floor_pos (w1 p1 w2 p2 : R) :
  0 < w1 -> 0 < w2 ->
  swpp [(w1, p1); (w2, p2)] - swp [(w1, p1); (w2, p2)] * swp [(w1, p1); (w2, p2)] / sw [(w1, p1); (w2, p2)]
  = w1 * w2 * (p1 - p2) * (p1 - p2) / (w1 + w2).
Proof.
  intros H1 H2. simpl. field. lra.
Qed.

(* Full-rank sanity check (k = d, r = 1 a.s., a single radius): the optimum is the
   Gaussian value p itself and the floor is 0. *)
Theorem gaussian_case (w p : R) :
  0 < w ->
  swp [(w, p)] / sw [(w, p)] = p /\
  swpp [(w, p)] - swp [(w, p)] * swp [(w, p)] / sw [(w, p)] = 0.
Proof.
  intros H. simpl. split; field; lra.
Qed.

(* Kernel positivity behind "Psi* is a Gaussian scale mixture":
   log(1 + x/t) - log(1 + x/(2t)) = log(2t + 2x) - log(2t + x) up to a constant, and
   its x-derivative is the product of two Stieltjes kernels, hence nonnegative. *)
Theorem cm_kernel (t x : R) :
  0 < t -> 0 <= x ->
  2 / (2 * t + 2 * x) - 1 / (2 * t + x) = t / ((t + x) * (2 * t + x)) /\
  0 < t / ((t + x) * (2 * t + x)).
Proof.
  intros Ht Hx. split.
  - field. split; lra.
  - apply Rdiv_lt_0_compat; [lra|]. apply Rmult_lt_0_compat; lra.
Qed.

Theorem thorin_increment_derivative (t x : R) :
  0 < t -> 0 <= x ->
  1 / (t + x) - 1 / (2 * t + x) = t / ((t + x) * (2 * t + x)).
Proof.
  intros Ht Hx. field. split; lra.
Qed.

(* Covariance factor of the optimal law: with a = k/2, b = (d-k)/2,
   E[B^(-3/2)] / E[B^(-1/2)] = (a + b - 3/2) / (a - 3/2) = (d - 3)/(k - 3) > d/k. *)
Theorem cov_factor (d k : R) :
  3 < k -> k < d ->
  (k / 2 + (d - k) / 2 - 3 / 2) / (k / 2 - 3 / 2) = (d - 3) / (k - 3) /\
  d / k < (d - 3) / (k - 3).
Proof.
  intros Hk Hd. split.
  - field. lra.
  - assert (E : (d - 3) / (k - 3) - d / k = 3 * (d - k) / (k * (k - 3))) by (field; lra).
    assert (0 < 3 * (d - k) / (k * (k - 3))).
    { apply Rdiv_lt_0_compat; [lra|]. apply Rmult_lt_0_compat; lra. }
    lra.
Qed.
