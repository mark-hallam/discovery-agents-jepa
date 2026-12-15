(* MAIN: kernel_pointwise finite_law_collapse_bound collapse_threshold_assembly *)
(* R1: exact collapse threshold of linear LeJEPA with population SIGReg.
   Deterministic core:
   - kernel_pointwise: the pointwise inequality whose expectation (y, b i.i.d. centred) gives
       S(law y) >= S0 - c0 Var(y) + 2 sqrt(pi) (sqrt 2 - 1) E phi(y^2/4).
   - finite_law_collapse_bound: that expectation carried out in full for every finitely
     supported centred law (double sum over atoms).
   - collapse_threshold_assembly: the final step, from the two matrix-trace bounds to L(W) >= L(0). *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
Local Open Scope R_scope.

Definition s2p : R := sqrt (2 * PI).
Definition sp : R := sqrt PI.
Definition c0 : R := s2p - sp / 2.
Definition S0 : R := s2p - 2 * sp + sqrt (2 * PI / 3).
Definition phi (q : R) : R := exp (- q) - 1 + q.
(* S(law of y) = E kern(y, y') for y, y' i.i.d.  (Gaussian-kernel form of the Epps-Pulley integral) *)
Definition kern (y b : R) : R :=
  s2p * exp (- ((y - b) ^ 2 / 2)) - 2 * sp * exp (- (y ^ 2 / 4)) + sqrt (2 * PI / 3).
Definition low (y b : R) : R :=
  S0 - s2p * ((y - b) ^ 2 / 2) + sp / 2 * y ^ 2
  + 2 * sp * (sqrt 2 - 1) * phi (y ^ 2 / 4)
  - s2p * y * (1 - exp (- (y ^ 2 / 2))) * b.

Lemma sp_pos : 0 < sp.
Proof. unfold sp. apply sqrt_lt_R0. exact PI_RGT_0. Qed.

Lemma s2p_eq : s2p = sqrt 2 * sp.
Proof. unfold s2p, sp. apply sqrt_mult; [lra | left; exact PI_RGT_0]. Qed.

Lemma sqrt2_pos : 0 < sqrt 2.
Proof. apply sqrt_lt_R0; lra. Qed.

Theorem kernel_pointwise : forall y b : R, low y b <= kern y b.
Proof.
  intros y b. unfold low, kern, S0, phi.
  set (A := y ^ 2 / 2). set (B := (y - b) ^ 2 / 2). set (q := y ^ 2 / 4).
  assert (HA : exp (- A) = exp (- q) * exp (- q)).
  { rewrite <- exp_plus. f_equal. unfold A, q. lra. }
  assert (HB : exp (- B) = exp (- A) * exp (A - B)).
  { rewrite <- exp_plus. f_equal. lra. }
  assert (H1 : 1 + (A - B) <= exp (A - B)) by apply exp_ineq1_le.
  assert (EA : 0 < exp (- A)) by apply exp_pos.
  assert (EA1 : exp (- A) <= 1).
  { rewrite <- exp_0. destruct (Req_dec A 0) as [->|Hn].
    - rewrite Ropp_0. lra.
    - left. apply exp_increasing. unfold A in *. nra. }
  assert (HBA : B - A = - y * b + b ^ 2 / 2) by (unfold A, B; field).
  (* step 1: convexity in b *)
  assert (K1 : exp (- A) - 1 + A - (1 - exp (- A)) * y * b <= exp (- B) - 1 + B).
  { rewrite HB.
    assert (exp (- A) * (1 + (A - B)) <= exp (- A) * exp (A - B)) by (apply Rmult_le_compat_l; lra).
    assert (0 <= (1 - exp (- A)) * (b ^ 2 / 2)) by (apply Rmult_le_pos; [lra | nra]).
    nra. }
  (* step 2: phi(2q) - 2 phi(q) = (1 - exp(-q))^2 >= 0 *)
  assert (K2 : 2 * (exp (- q) - 1 + q) <= exp (- A) - 1 + A).
  { rewrite HA. replace A with (2 * q) by (unfold A, q; lra).
    assert (0 <= (1 - exp (- q)) ^ 2) by apply pow2_ge_0. nra. }
  pose proof sp_pos as Hsp. pose proof sqrt2_pos as Hs2.
  rewrite s2p_eq.
  assert (K3 : 0 <= sqrt 2 * sp) by nra.
  assert (M1 : sqrt 2 * sp * (exp (- A) - 1 + A - (1 - exp (- A)) * y * b)
               <= sqrt 2 * sp * (exp (- B) - 1 + B)) by (apply Rmult_le_compat_l; assumption).
  assert (M2 : sqrt 2 * sp * (2 * (exp (- q) - 1 + q))
               <= sqrt 2 * sp * (exp (- A) - 1 + A)) by (apply Rmult_le_compat_l; assumption).
  replace (y ^ 2) with (4 * q) by (unfold q; lra).
  replace (y ^ 2 / 2) with A in * by reflexivity.
  lra.
Qed.

(* ---------- finite sums ---------- *)
Lemma sum_n_le_R : forall (a b : nat -> R) (m : nat),
  (forall i, a i <= b i) -> sum_n a m <= sum_n b m.
Proof.
  intros a b m H. induction m.
  - rewrite !sum_O. apply H.
  - rewrite !sum_Sn. unfold plus; simpl. pose proof (H (S m)). lra.
Qed.

Lemma sum_n_lin3 : forall (p f g : nat -> R) (a b c : R) (m : nat),
  sum_n (fun i => p i * (a + b * f i + c * g i)) m
  = a * sum_n p m + b * sum_n (fun i => p i * f i) m + c * sum_n (fun i => p i * g i) m.
Proof.
  intros p f g a b c m. induction m.
  - rewrite !sum_O. change (p 0%nat * (a + b * f 0%nat + c * g 0%nat) = a * p 0%nat + b * (p 0%nat * f 0%nat) + c * (p 0%nat * g 0%nat)). ring.
  - rewrite !sum_Sn. rewrite IHm. unfold plus; simpl. ring.
Qed.

Lemma sum_n_ext_R : forall (a b : nat -> R) (m : nat),
  (forall i : nat, a i = b i :> R) -> sum_n a m = sum_n b m.
Proof. intros a b m H. apply sum_n_ext. exact H. Qed.

Lemma sum_n_scal_R : forall (a : nat -> R) (c : R) (m : nat),
  sum_n (fun i => c * a i) m = c * sum_n a m.
Proof.
  intros a c m. induction m.
  - rewrite !sum_O. reflexivity.
  - rewrite !sum_Sn. rewrite IHm. unfold plus; simpl. ring.
Qed.

(* For every finitely supported centred law  sum_i p_i delta_{y_i}  (i = 0..m):
   S(law) = sum_i sum_j p_i p_j kern(y_i, y_j)
          >= S0 - c0 * Var + 2 sqrt(pi) (sqrt 2 - 1) * E phi(y^2/4).                         *)
Theorem finite_law_collapse_bound :
  forall (m : nat) (p y : nat -> R),
    (forall i, 0 <= p i) ->
    sum_n p m = 1 ->
    sum_n (fun i => p i * y i) m = 0 ->
    S0 - c0 * sum_n (fun i => p i * y i ^ 2) m
       + 2 * sp * (sqrt 2 - 1) * sum_n (fun i => p i * phi (y i ^ 2 / 4)) m
    <= sum_n (fun i => sum_n (fun j => p i * p j * kern (y i) (y j)) m) m.
Proof.
  intros m p y Hp H1 Hc.
  set (M2 := sum_n (fun i => p i * y i ^ 2) m).
  set (Ph := sum_n (fun i => p i * phi (y i ^ 2 / 4)) m).
  apply Rle_trans with
    (sum_n (fun i => sum_n (fun j => p i * p j * low (y i) (y j)) m) m).
  2:{ apply sum_n_le_R. intro i. apply sum_n_le_R. intro j.
      apply Rmult_le_compat_l.
      - apply Rmult_le_pos; apply Hp.
      - apply kernel_pointwise. }
  (* inner sum *)
  assert (Hin : forall i,
     sum_n (fun j => p i * p j * low (y i) (y j)) m
     = p i * ((S0 - s2p / 2 * M2) + (sp / 2 - s2p / 2) * y i ^ 2
              + (2 * sp * (sqrt 2 - 1)) * phi (y i ^ 2 / 4)) :> R).
  { intro i.
    transitivity (p i * sum_n (fun j => p j *
        ((S0 - s2p / 2 * y i ^ 2 + sp / 2 * y i ^ 2 + 2 * sp * (sqrt 2 - 1) * phi (y i ^ 2 / 4))
         + (s2p * y i - s2p * y i * (1 - exp (- (y i ^ 2 / 2)))) * y j
         + (- s2p / 2) * y j ^ 2)) m).
    - rewrite <- sum_n_scal_R. apply sum_n_ext_R. intro j. unfold low. field.
    - rewrite sum_n_lin3. rewrite H1, Hc. fold M2. field. }
  rewrite (sum_n_ext_R _ _ m Hin).
  rewrite sum_n_lin3. rewrite H1. fold M2. fold Ph. unfold c0. lra.
Qed.

(* Final assembly.  T = tr(W Sigma W^T) >= 0, Lp = prediction loss, Rg = population SIGReg.
   Hypotheses are the two bounds proved in R1.md (Rayleigh quotient; averaged collapse bound). *)
Theorem collapse_threshold_assembly :
  forall lam mu d T Lp Rg : R,
    0 < lam < 1 -> 0 < d -> 0 <= T ->
    mu * T <= Lp ->
    S0 - c0 / d * T <= Rg ->
    lam * c0 <= (1 - lam) * mu * d ->
    lam * S0 <= (1 - lam) * Lp + lam * Rg.
Proof.
  intros lam mu d T Lp Rg Hl Hd HT HLp HRg Hth.
  assert (Hk : c0 / d * d = c0) by (field; lra).
  revert HRg Hk. generalize (c0 / d). intros k HRg Hk.
  assert (B1 : lam * k <= (1 - lam) * mu).
  { apply Rmult_le_reg_r with d; [lra|].
    replace (lam * k * d) with (lam * c0) by (rewrite <- Hk; ring). lra. }
  assert (B2 : lam * k * T <= (1 - lam) * mu * T) by (apply Rmult_le_compat_r; lra).
  assert (A1 : (1 - lam) * (mu * T) <= (1 - lam) * Lp) by (apply Rmult_le_compat_l; lra).
  assert (A2 : lam * (S0 - k * T) <= lam * Rg) by (apply Rmult_le_compat_l; lra).
  lra.
Qed.
