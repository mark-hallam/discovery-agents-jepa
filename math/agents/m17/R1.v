(* MAIN: pythagoras floor_bound floor_unique phase_floor variance_formula variance_exceeds_trace_match *)
(* R1.v -- deterministic core of result R1 (SIGReg-optimal law on a k-dimensional subspace).

   In the written proof, for a fixed frequency point (s,v) the population SIGReg integrand is a
   weighted least-squares problem in the single complex unknown z = psi_mu(s v):
        E_B [ w_B |z - c_B|^2 ],
   where the weights w_B > 0 and the (possibly complex) targets c_B are indexed by the random
   quantity B (and, for affine subspaces, a phase).  Here the expectation is replaced by an
   arbitrary finite weighted sum over a list of triples (w, a, b)  (weight w, target a + i b),
   and z = x + i y.  The theorems below are the exact Pythagoras identity, the resulting floor,
   uniqueness of the minimiser, the fact that phases can only raise the floor (affine case),
   and the algebra of the variance formula in part (iii). *)
From Coq Require Import Reals Lra Psatz List.
Import ListNotations.
Local Open Scope R_scope.

Definition triple := (R * R * R)%type.   (* (w, a, b) *)

Fixpoint sw (l : list triple) : R :=
  match l with [] => 0 | (w, _, _) :: t => w + sw t end.
Fixpoint swa (l : list triple) : R :=
  match l with [] => 0 | (w, a, _) :: t => w * a + swa t end.
Fixpoint swb (l : list triple) : R :=
  match l with [] => 0 | (w, _, b) :: t => w * b + swb t end.
Fixpoint swq (l : list triple) : R :=
  match l with [] => 0 | (w, a, b) :: t => w * (a * a + b * b) + swq t end.
(* weighted squared distance of z = x + i y to the targets *)
Fixpoint loss (l : list triple) (x y : R) : R :=
  match l with
  | [] => 0
  | (w, a, b) :: t => w * ((x - a) * (x - a) + (y - b) * (y - b)) + loss t x y
  end.

Definition floor_val (l : list triple) : R :=
  swq l - (swa l * swa l + swb l * swb l) / sw l.

Lemma loss_expand (l : list triple) (x y : R) :
  loss l x y = sw l * (x * x + y * y) - 2 * x * swa l - 2 * y * swb l + swq l.
Proof.
  induction l as [| [[w a] b] t IH]; simpl.
  - ring.
  - rewrite IH. ring.
Qed.

(* Pythagoras: loss = floor + (total weight) * |z - z_star|^2, z_star = weighted mean of targets *)
Theorem pythagoras (l : list triple) (x y : R) :
  sw l > 0 ->
  loss l x y =
    floor_val l
    + sw l * ((x - swa l / sw l) * (x - swa l / sw l)
              + (y - swb l / sw l) * (y - swb l / sw l)).
Proof.
  intros H. rewrite loss_expand. unfold floor_val. field. intro K; lra.
Qed.

Lemma sq_sum_nonneg (p q : R) : 0 <= p * p + q * q.
Proof. nra. Qed.

Theorem floor_bound (l : list triple) (x y : R) :
  sw l > 0 -> floor_val l <= loss l x y.
Proof.
  intros H. rewrite (pythagoras l x y H).
  assert (0 <= sw l * ((x - swa l / sw l) * (x - swa l / sw l)
                       + (y - swb l / sw l) * (y - swb l / sw l))).
  { apply Rmult_le_pos; [lra | apply sq_sum_nonneg]. }
  lra.
Qed.

Theorem floor_unique (l : list triple) (x y : R) :
  sw l > 0 -> loss l x y = floor_val l ->
  x = swa l / sw l /\ y = swb l / sw l.
Proof.
  intros H E. rewrite (pythagoras l x y H) in E.
  set (p := x - swa l / sw l) in *. set (q := y - swb l / sw l) in *.
  assert (Hz : sw l * (p * p + q * q) = 0) by lra.
  assert (Hpq : p * p + q * q = 0).
  { destruct (Rmult_integral _ _ Hz) as [K | K]; [lra | exact K]. }
  assert (Hp : p = 0) by nra.
  assert (Hq : q = 0) by nra.
  unfold p in Hp. unfold q in Hq. split; lra.
Qed.

(* Affine case: targets with phases.  l1 has real targets c >= 0 (third component 0),
   l2 has the same weights and complex targets (a, b) with a^2 + b^2 <= c^2 (in the proof:
   a + i b = c * exp(-i theta)).  Then the floor of l2 is at least the floor of l1. *)
Inductive dominated : list triple -> list triple -> Prop :=
| dom_nil : dominated [] []
| dom_cons : forall w c a b l1 l2,
    0 <= w -> 0 <= c -> a * a + b * b = c * c ->
    dominated l1 l2 ->
    dominated ((w, c, 0) :: l1) ((w, a, b) :: l2).

Lemma sq_nonneg (p : R) : 0 <= p * p.
Proof. nra. Qed.

(* one step of the triangle inequality | sum w c e^{-i theta} | <= sum w c *)
Lemma cs_step (A B C a b c w : R) :
  0 <= w -> 0 <= c -> a * a + b * b = c * c -> 0 <= C -> A * A + B * B <= C * C ->
  (w * a + A) * (w * a + A) + (w * b + B) * (w * b + B) <= (w * c + C) * (w * c + C).
Proof.
  intros Hw Hc Hab HC Q.
  assert (L : (A * a + B * b) * (A * a + B * b) <= (A * A + B * B) * (a * a + b * b)).
  { pose proof (sq_nonneg (A * b - B * a)) as S.
    replace ((A * A + B * B) * (a * a + b * b))
      with ((A * a + B * b) * (A * a + B * b) + (A * b - B * a) * (A * b - B * a)) by ring.
    lra. }
  assert (M : (A * A + B * B) * (a * a + b * b) <= (C * C) * (c * c)).
  { rewrite Hab. apply Rmult_le_compat_r; [apply sq_nonneg | exact Q]. }
  assert (P : 0 <= C * c) by (apply Rmult_le_pos; assumption).
  assert (CS : A * a + B * b <= C * c).
  { destruct (Rle_or_lt (A * a + B * b) (C * c)) as [K | K]; [exact K |].
    exfalso.
    assert (T : (C * c) * (C * c) < (A * a + B * b) * (A * a + B * b)).
    { apply Rmult_le_0_lt_compat; lra. }
    replace ((C * C) * (c * c)) with ((C * c) * (C * c)) in M by ring. lra. }
  assert (W1 : w * (A * a + B * b) <= w * (C * c)) by (apply Rmult_le_compat_l; assumption).
  replace ((w * a + A) * (w * a + A) + (w * b + B) * (w * b + B))
    with (w * w * (a * a + b * b) + 2 * (w * (A * a + B * b)) + (A * A + B * B)) by ring.
  replace ((w * c + C) * (w * c + C)) with (w * w * (c * c) + 2 * (w * (C * c)) + C * C) by ring.
  rewrite Hab. lra.
Qed.

Lemma dominated_facts (l1 l2 : list triple) :
  dominated l1 l2 ->
  sw l1 = sw l2 /\ swq l1 = swq l2 /\ swb l1 = 0 /\ 0 <= swa l1 /\
  swa l2 * swa l2 + swb l2 * swb l2 <= swa l1 * swa l1.
Proof.
  induction 1 as [| w c a b l1 l2 Hw Hc Hab Hd IH]; simpl.
  - repeat split; lra.
  - destruct IH as (E1 & E2 & E3 & P & Q).
    repeat split.
    + lra.
    + rewrite E2, Hab. ring.
    + lra.
    + assert (0 <= w * c) by (apply Rmult_le_pos; lra). lra.
    + apply cs_step; assumption.
Qed.

Theorem phase_floor (l1 l2 : list triple) :
  dominated l1 l2 -> sw l1 > 0 -> floor_val l1 <= floor_val l2.
Proof.
  intros Hd Hs. destruct (dominated_facts l1 l2 Hd) as (E1 & E2 & E3 & P & Q).
  unfold floor_val. rewrite <- E1, <- E2, E3.
  assert (Hi : 0 < / sw l1) by (apply Rinv_0_lt_compat; lra).
  unfold Rdiv.
  assert ((swa l2 * swa l2 + swb l2 * swb l2) * / sw l1
          <= (swa l1 * swa l1 + 0 * 0) * / sw l1).
  { apply Rmult_le_compat_r; lra. }
  lra.
Qed.

(* Part (iii): with alpha = (k-1)/2 and beta = (d-k)/2, the per-coordinate variance
   1 + beta/(alpha-1) of mu_star equals (d-3)/(k-3) ... *)
Theorem variance_formula (k d : R) :
  3 < k ->
  1 + ((d - k) / 2) / ((k - 1) / 2 - 1) = (d - 3) / (k - 3).
Proof. intros H. field. intro K; lra. Qed.

(* ... and is strictly larger than d/k (the trace-matching Gaussian value) when 3 < k < d *)
Theorem variance_exceeds_trace_match (k d : R) :
  3 < k -> k < d -> d / k < (d - 3) / (k - 3).
Proof.
  intros H1 H2.
  assert (E : (d - 3) / (k - 3) - d / k = 3 * (d - k) / (k * (k - 3))) by (field; split; intro K; lra).
  assert (0 < 3 * (d - k) / (k * (k - 3))).
  { apply Rdiv_lt_0_compat; [lra | apply Rmult_lt_0_compat; lra]. }
  lra.
Qed.
