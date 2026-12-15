(* MAIN: closed_form_bridge collapse_phase spread_phase root_unique pure_sigreg_root variance_below_one *)
(* R1: exact phase diagram of scalar population LeJEPA on a symmetric binary latent.
   The objective L below is the closed form of
     (1-lam) * E (z - z')^2 + lam * int |psi_z(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt
   for z in {p,q} with probability 1/2 each and P(z' <> z) = eps (the Gaussian integrals are
   evaluated in the written proof, R1.md step 1; sqrt(2 pi) is written sqrt 2 * sqrt PI). *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

(* population SIGReg (Epps-Pulley against N(0,1), Gaussian window) of the law (delta_p+delta_q)/2 *)
Definition S (p q : R) : R :=
  sqrt 2 * sqrt PI / 2 * (1 + exp (- ((p - q)^2 / 2)))
  - sqrt PI * (exp (- (p^2 / 4)) + exp (- (q^2 / 4))) + sqrt (2 * PI / 3).

(* population LeJEPA loss: prediction term eps*(p-q)^2, weight lam on SIGReg *)
Definition L (lam eps p q : R) : R := (1 - lam) * eps * (p - q)^2 + lam * S p q.

(* prediction-to-regulariser ratio *)
Definition tau (lam eps : R) : R := 4 * (1 - lam) * eps / (lam * sqrt PI).

(* normalised objective *)
Definition G (t p q : R) : R :=
  t * ((p - q)^2 / 4) + sqrt 2 / 2 * (1 + exp (- ((p - q)^2 / 2)))
  - (exp (- (p^2 / 4)) + exp (- (q^2 / 4))).

Definition Phi (t x : R) : R := t * x + sqrt 2 / 2 * (1 + exp (-2 * x)) - 2 * exp (- x / 4).
Definition B (t x : R) : R := t * exp (2 * x) + exp (7 * x / 4) / 2 - sqrt 2.

Lemma sqrtPI_pos : 0 < sqrt PI.
Proof. apply sqrt_lt_R0. apply PI_RGT_0. Qed.

Lemma closed_form_bridge lam eps p q : 0 < lam ->
  L lam eps p q = lam * sqrt PI * G (tau lam eps) p q + lam * sqrt (2 * PI / 3).
Proof.
  intros Hl. unfold L, S, G, tau. pose proof sqrtPI_pos. field. split; lra.
Qed.

Lemma exp_le x y : x <= y -> exp x <= exp y.
Proof. intros [H|H]; [left; now apply exp_increasing | subst; lra]. Qed.

(* strict monotonicity from the sign of the derivative *)
Lemma incr (f f' : R -> R) a b : a < b ->
  (forall c, a <= c <= b -> is_derive f c (f' c)) ->
  (forall c, a < c < b -> 0 < f' c) -> f a < f b.
Proof.
  intros Hab Hd Hp.
  destruct (MVT_cor2 f f' a b Hab) as [c [Hc1 Hc2]].
  - intros c Hc. apply is_derive_Reals. now apply Hd.
  - assert (0 < f' c * (b - a)) by (apply Rmult_lt_0_compat; [now apply Hp | lra]). lra.
Qed.

Lemma decr (f f' : R -> R) a b : a < b ->
  (forall c, a <= c <= b -> is_derive f c (f' c)) ->
  (forall c, a < c < b -> f' c < 0) -> f b < f a.
Proof.
  intros Hab Hd Hp.
  destruct (MVT_cor2 f f' a b Hab) as [c [Hc1 Hc2]].
  - intros c Hc. apply is_derive_Reals. now apply Hd.
  - assert (0 < (- f' c) * (b - a)) by (apply Rmult_lt_0_compat; [specialize (Hp c Hc2); lra | lra]). lra.
Qed.

(* ---------- cosh y < exp (y^2/2) for y <> 0 ---------- *)
Lemma j_pos y : 0 < y -> 0 < y * (exp y + exp (- y)) - (exp y - exp (- y)).
Proof.
  intros Hy.
  pose (j := fun t : R => t * (exp t + exp (- t)) - (exp t - exp (- t))).
  assert (H0 : j 0 = 0) by (unfold j; rewrite Ropp_0; ring).
  assert (H : j 0 < j y).
  { apply (incr j (fun t => t * (exp t - exp (- t)))); auto.
    - intros c _. unfold j. auto_derive; [exact I | ring].
    - intros c Hc. apply Rmult_lt_0_compat; [lra|].
      assert (exp (- c) < exp c) by (apply exp_increasing; lra). lra. }
  rewrite H0 in H. exact H.
Qed.

Lemma cosh_lt_pos y : 0 < y -> exp y + exp (- y) < 2 * exp (y * y / 2).
Proof.
  intros Hy.
  pose (g := fun t : R => exp (- (t * t / 2)) * (exp t + exp (- t))).
  assert (H0 : g 0 = 2).
  { unfold g. replace (- (0 * 0 / 2)) with 0 by field. rewrite Ropp_0, exp_0. ring. }
  assert (H : g y < g 0).
  { apply (decr g (fun t => - (exp (- (t * t / 2)) * (t * (exp t + exp (- t)) - (exp t - exp (- t)))))); auto.
    - intros c _. unfold g. auto_derive; [exact I | unfold Rdiv; field].
    - intros c Hc. pose proof (j_pos c (proj1 Hc)). pose proof (exp_pos (- (c * c / 2))).
      assert (0 < exp (- (c * c / 2)) * (c * (exp c + exp (- c)) - (exp c - exp (- c))))
        by (now apply Rmult_lt_0_compat). lra. }
  rewrite H0 in H. unfold g in H.
  assert (E : exp (y * y / 2) * exp (- (y * y / 2)) = 1)
    by (rewrite <- exp_plus, Rplus_opp_r; apply exp_0).
  pose proof (exp_pos (y * y / 2)) as Hp.
  replace (exp y + exp (- y))
    with (exp (y * y / 2) * (exp (- (y * y / 2)) * (exp y + exp (- y))))
    by (rewrite <- Rmult_assoc, E; ring).
  rewrite (Rmult_comm 2). now apply Rmult_lt_compat_l.
Qed.

Lemma cosh_lt y : y <> 0 -> exp y + exp (- y) < 2 * exp (y * y / 2).
Proof.
  intros Hy. destruct (Rlt_le_dec 0 y) as [H|H].
  - now apply cosh_lt_pos.
  - assert (H1 : 0 < - y) by lra. pose proof (cosh_lt_pos (- y) H1) as H2.
    rewrite Ropp_involutive in H2.
    replace (- y * - y / 2) with (y * y / 2) in H2 by field. lra.
Qed.

Lemma cosh_le y : exp y + exp (- y) <= 2 * exp (y * y / 2).
Proof.
  destruct (Req_dec y 0) as [->|H].
  - replace (0 * 0 / 2) with 0 by field. rewrite Ropp_0, exp_0. lra.
  - left. now apply cosh_lt.
Qed.

(* ---------- symmetrisation: for (p-q)^2 <= 8 the midpoint must be 0 ---------- *)
Lemma split_exp p q :
  exp (- (p^2 / 4)) + exp (- (q^2 / 4)) =
  exp (- (((p + q) / 2)^2 + ((p - q) / 2)^2) / 4)
  * (exp (- ((p + q) / 2 * ((p - q) / 2) / 2)) + exp (- - ((p + q) / 2 * ((p - q) / 2) / 2))).
Proof.
  rewrite Rmult_plus_distr_l, <- !exp_plus. f_equal; f_equal; field.
Qed.

Lemma sym_le p q : (p - q)^2 <= 8 ->
  exp (- (p^2 / 4)) + exp (- (q^2 / 4)) <= 2 * exp (- ((p - q)^2 / 16)).
Proof.
  intros H8. rewrite split_exp.
  set (m := (p + q) / 2). set (c := (p - q) / 2).
  assert (Hc : c * c <= 2) by (unfold c; nra).
  set (y := - (m * c / 2)).
  pose proof (cosh_le y) as Hy.
  pose proof (exp_pos (- (m^2 + c^2) / 4)) as HA.
  apply Rle_trans with (exp (- (m^2 + c^2) / 4) * (2 * exp (y * y / 2))).
  - apply Rmult_le_compat_l; [lra | exact Hy].
  - replace (exp (- (m^2 + c^2) / 4) * (2 * exp (y * y / 2)))
      with (2 * exp (- (m^2 + c^2) / 4 + y * y / 2)) by (rewrite exp_plus; ring).
    apply Rmult_le_compat_l; [lra|]. apply exp_le.
    replace (- ((p - q)^2 / 16)) with (- (c * c / 4)) by (unfold c; field).
    unfold y. assert (0 <= m * m * (2 - c * c)) by (apply Rmult_le_pos; nra). nra.
Qed.

Lemma sym_lt p q : (p - q)^2 <= 8 -> p + q <> 0 ->
  exp (- (p^2 / 4)) + exp (- (q^2 / 4)) < 2 * exp (- ((p - q)^2 / 16)).
Proof.
  intros H8 Hm. rewrite split_exp.
  set (m := (p + q) / 2). set (c := (p - q) / 2).
  assert (Hc : c * c <= 2) by (unfold c; nra).
  assert (Hm0 : m <> 0) by (unfold m; lra).
  set (y := - (m * c / 2)).
  pose proof (exp_pos (- (m^2 + c^2) / 4)) as HA.
  replace (- ((p - q)^2 / 16)) with (- (c * c / 4)) by (unfold c; field).
  assert (Hexp : - (m^2 + c^2) / 4 + y * y / 2 <= - (c * c / 4)).
  { unfold y. assert (0 <= m * m * (2 - c * c)) by (apply Rmult_le_pos; nra). nra. }
  destruct (Req_dec y 0) as [Hy0|Hy0].
  - (* y = 0, hence c = 0 and the exponent is strictly smaller *)
    assert (Hc0 : c = 0).
    { assert (m * c = 0) by (unfold y in Hy0; lra).
      destruct (Rmult_integral _ _ H); [contradiction | assumption]. }
    fold y. rewrite Hy0, Ropp_0, exp_0, Hc0.
    replace (- (0 * 0 / 4)) with 0 by field. rewrite exp_0.
    assert (exp (- (m^2 + 0^2) / 4) < exp 0).
    { apply exp_increasing. assert (0 < m * m) by nra. nra. }
    rewrite exp_0 in H. lra.
  - pose proof (cosh_lt y Hy0) as Hy. fold y.
    apply Rlt_le_trans with (exp (- (m^2 + c^2) / 4) * (2 * exp (y * y / 2))).
    + apply Rmult_lt_compat_l; [lra | exact Hy].
    + replace (exp (- (m^2 + c^2) / 4) * (2 * exp (y * y / 2)))
        with (2 * exp (- (m^2 + c^2) / 4 + y * y / 2)) by (rewrite exp_plus; ring).
      apply Rmult_le_compat_l; [lra|]. now apply exp_le.
Qed.

(* ---------- far region: (p-q)^2 > 8 ---------- *)
Lemma far_nonneg a b : 0 <= a -> 0 <= b -> 8 < (a + b)^2 ->
  exp (- (a^2 / 4)) + exp (- (b^2 / 4)) <= 2 * exp (- (1 / 2)).
Proof.
  intros Ha Hb H8.
  set (r := sqrt 2).
  assert (Hr : r * r = 2) by (apply sqrt_sqrt; lra).
  assert (Hr0 : 0 < r) by (apply sqrt_lt_R0; lra).
  assert (Hab : 2 * r < a + b) by nra.
  assert (Hkey : forall u v, 0 <= u -> u < r -> 2 * r - u <= v ->
            exp (- (u^2 / 4)) + exp (- (v^2 / 4)) <= 2 * exp (- (1 / 2))).
  { intros u v Hu Hur Hv.
    assert (Hs := sym_le u (u - 2 * r)).
    replace ((u - (u - 2 * r))^2) with (4 * (r * r)) in Hs by ring.
    rewrite Hr in Hs.
    replace (- (4 * 2 / 16)) with (- (1 / 2)) in Hs by field.
    assert (exp (- (v^2 / 4)) <= exp (- ((u - 2 * r)^2 / 4))) by (apply exp_le; nra).
    assert (4 * 2 <= 8) by lra. specialize (Hs H0). lra. }
  destruct (Rlt_le_dec a r) as [Har|Har].
  - apply Hkey; lra.
  - destruct (Rlt_le_dec b r) as [Hbr|Hbr].
    + rewrite Rplus_comm. apply Hkey; lra.
    + assert (exp (- (a^2 / 4)) <= exp (- (1 / 2))) by (apply exp_le; nra).
      assert (exp (- (b^2 / 4)) <= exp (- (1 / 2))) by (apply exp_le; nra). lra.
Qed.

Lemma far_le p q : 8 < (p - q)^2 ->
  exp (- (p^2 / 4)) + exp (- (q^2 / 4)) <= 2 * exp (- (1 / 2)).
Proof.
  intros H8.
  replace (p^2) with ((Rabs p)^2) by (rewrite <- Rsqr_pow2, <- Rsqr_abs, Rsqr_pow2; reflexivity).
  replace (q^2) with ((Rabs q)^2) by (rewrite <- Rsqr_pow2, <- Rsqr_abs, Rsqr_pow2; reflexivity).
  apply far_nonneg; try apply Rabs_pos.
  assert (Hp : (Rabs p)^2 = p^2) by (rewrite <- Rsqr_pow2, <- Rsqr_abs, Rsqr_pow2; reflexivity).
  assert (Hq : (Rabs q)^2 = q^2) by (rewrite <- Rsqr_pow2, <- Rsqr_abs, Rsqr_pow2; reflexivity).
  assert (Hpq : - (p * q) <= Rabs p * Rabs q).
  { rewrite <- Rabs_mult. pose proof (Rle_abs (- (p * q))) as H. rewrite Rabs_Ropp in H. exact H. }
  nra.
Qed.

Lemma G_far t p q : 0 <= t -> 8 < (p - q)^2 -> Phi t 0 < G t p q.
Proof.
  intros Ht H8. pose proof (far_le p q H8) as Hf.
  pose proof (exp_pos (- ((p - q)^2 / 2))) as HE.
  unfold Phi, G.
  replace (-2 * 0) with 0 by ring. replace (- 0 / 4) with 0 by field. rewrite exp_0.
  assert (0 <= t * ((p - q)^2 / 4)) by (apply Rmult_le_pos; nra).
  assert (Hnum : sqrt 2 / 2 * (1 + 1) - 2 * 1 < sqrt 2 / 2 - 2 * exp (- (1 / 2))) by interval.
  assert (0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  nra.
Qed.

(* ---------- reduction to the symmetric slice ---------- *)
Lemma G_ge_Phi t p q : (p - q)^2 <= 8 -> Phi t ((p - q)^2 / 4) <= G t p q.
Proof.
  intros H8. pose proof (sym_le p q H8) as Hs. unfold Phi, G.
  replace (-2 * ((p - q)^2 / 4)) with (- ((p - q)^2 / 2)) by field.
  replace (- ((p - q)^2 / 4) / 4) with (- ((p - q)^2 / 16)) by field. lra.
Qed.

Lemma G_gt_Phi t p q : (p - q)^2 <= 8 -> p + q <> 0 -> Phi t ((p - q)^2 / 4) < G t p q.
Proof.
  intros H8 Hm. pose proof (sym_lt p q H8 Hm) as Hs. unfold Phi, G.
  replace (-2 * ((p - q)^2 / 4)) with (- ((p - q)^2 / 2)) by field.
  replace (- ((p - q)^2 / 4) / 4) with (- ((p - q)^2 / 16)) by field. lra.
Qed.

Lemma G_sym t x : 0 <= x -> G t (sqrt x) (- sqrt x) = Phi t x.
Proof.
  intros Hx. unfold G, Phi.
  assert (H : sqrt x * sqrt x = x) by (now apply sqrt_sqrt).
  replace ((sqrt x - - sqrt x)^2) with (4 * (sqrt x * sqrt x)) by ring.
  replace ((- sqrt x)^2) with (sqrt x * sqrt x) by ring.
  replace ((sqrt x)^2) with (sqrt x * sqrt x) by ring.
  rewrite H.
  replace (- (4 * x / 2)) with (-2 * x) by field.
  replace (- (x / 4)) with (- x / 4) by field. field.
Qed.

(* ---------- the slice: Phi' = exp(-2x) * B, B strictly increasing ---------- *)
Lemma Phi_deriv t x : is_derive (Phi t) x (exp (-2 * x) * B t x).
Proof.
  unfold Phi, B. auto_derive; [exact I|].
  assert (E1 : exp (-2 * x) * exp (2 * x) = 1)
    by (rewrite <- exp_plus; replace (-2 * x + 2 * x) with 0 by ring; apply exp_0).
  assert (E2 : exp (-2 * x) * exp (7 * x / 4) = exp (- x * / 4))
    by (rewrite <- exp_plus; f_equal; field).
  replace (exp (-2 * x) * (t * exp (2 * x) + exp (7 * x / 4) / 2 - sqrt 2))
    with (t * (exp (-2 * x) * exp (2 * x)) + (exp (-2 * x) * exp (7 * x / 4)) / 2
          - sqrt 2 * exp (-2 * x)) by field.
  rewrite E1, E2. field.
Qed.

Lemma B_incr t x y : 0 <= t -> x < y -> B t x < B t y.
Proof.
  intros Ht Hxy. unfold B.
  assert (exp (2 * x) < exp (2 * y)) by (apply exp_increasing; lra).
  assert (exp (7 * x / 4) < exp (7 * y / 4)) by (apply exp_increasing; lra).
  assert (t * exp (2 * x) <= t * exp (2 * y)) by (apply Rmult_le_compat_l; lra). lra.
Qed.

Lemma B_cont t : continuity (B t).
Proof.
  intro x. apply derivable_continuous_pt. apply ex_derive_Reals_0.
  unfold B. auto_derive. exact I.
Qed.

Lemma Phi_up t a b : 0 <= t -> 0 <= B t a -> a < b -> Phi t a < Phi t b.
Proof.
  intros Ht Ha Hab.
  apply (incr (Phi t) (fun x => exp (-2 * x) * B t x)); auto.
  - intros c _. apply Phi_deriv.
  - intros c Hc. apply Rmult_lt_0_compat; [apply exp_pos|].
    pose proof (B_incr t a c Ht (proj1 Hc)). lra.
Qed.

Lemma Phi_down t a b : 0 <= t -> B t b <= 0 -> a < b -> Phi t b < Phi t a.
Proof.
  intros Ht Hb Hab.
  apply (decr (Phi t) (fun x => exp (-2 * x) * B t x)); auto.
  - intros c _. apply Phi_deriv.
  - intros c Hc. pose proof (B_incr t c b Ht (proj2 Hc)). pose proof (exp_pos (-2 * c)). nra.
Qed.

Lemma sqrt2_exp : exp (3 / 2 * ln 2) = 2 * sqrt 2.
Proof.
  replace (3 / 2 * ln 2) with (ln 2 + ln 2 / 2) by field.
  rewrite exp_plus, exp_ln by lra.
  f_equal. symmetry. apply sqrt_lem_1; [lra | left; apply exp_pos |].
  rewrite <- exp_plus. replace (ln 2 / 2 + ln 2 / 2) with (ln 2) by field. apply exp_ln; lra.
Qed.

Lemma B_x0 t : B t (6 / 7 * ln 2) = t * exp (2 * (6 / 7 * ln 2)).
Proof.
  unfold B. replace (7 * (6 / 7 * ln 2) / 4) with (3 / 2 * ln 2) by field.
  rewrite sqrt2_exp. field.
Qed.

Lemma B_0 t : B t 0 = t + 1 / 2 - sqrt 2.
Proof.
  unfold B. replace (2 * 0) with 0 by ring. replace (7 * 0 / 4) with 0 by field.
  rewrite exp_0. field.
Qed.

Lemma tau_nonneg lam eps : 0 < lam <= 1 -> 0 <= eps -> 0 <= tau lam eps.
Proof.
  intros Hl He. unfold tau. pose proof sqrtPI_pos.
  apply Rmult_le_pos; [nra|]. left. apply Rinv_0_lt_compat. nra.
Qed.

(* ---------- MAIN THEOREMS ---------- *)

(* (a) collapse phase: if tau >= sqrt 2 - 1/2, complete collapse (0,0) is the unique global minimiser *)
Theorem collapse_phase lam eps p q :
  0 < lam <= 1 -> 0 <= eps -> sqrt 2 - 1 / 2 <= tau lam eps ->
  ~ (p = 0 /\ q = 0) -> L lam eps 0 0 < L lam eps p q.
Proof.
  intros Hl He Ht Hpq.
  pose proof (tau_nonneg lam eps Hl He) as Ht0.
  rewrite !closed_form_bridge by lra.
  assert (HG : G (tau lam eps) 0 0 < G (tau lam eps) p q).
  { replace (G (tau lam eps) 0 0) with (Phi (tau lam eps) 0)
      by (rewrite <- (G_sym _ 0) by lra; rewrite sqrt_0, Ropp_0; reflexivity).
    assert (HB : 0 <= B (tau lam eps) 0) by (rewrite B_0; lra).
    destruct (Rle_lt_dec ((p - q)^2) 8) as [H8|H8].
    - destruct (Req_dec (p + q) 0) as [Hm|Hm].
      + assert (0 < (p - q)^2 / 4).
        { assert (p <> 0) by (intro; apply Hpq; split; lra). nra. }
        apply Rlt_le_trans with (Phi (tau lam eps) ((p - q)^2 / 4)).
        * now apply Phi_up.
        * now apply G_ge_Phi.
      + apply Rle_lt_trans with (Phi (tau lam eps) ((p - q)^2 / 4)).
        * assert (0 <= (p - q)^2 / 4) by (pose proof (pow2_ge_0 (p - q)); lra).
          destruct H as [H|H]; [left; now apply Phi_up | rewrite <- H; lra].
        * now apply G_gt_Phi.
    - now apply G_far. }
  pose proof sqrtPI_pos.
  assert (0 < lam * sqrt PI) by (apply Rmult_lt_0_compat; lra).
  assert (lam * sqrt PI * G (tau lam eps) 0 0 < lam * sqrt PI * G (tau lam eps) p q)
    by (now apply Rmult_lt_compat_l).
  lra.
Qed.

(* (b) spread phase: if tau < sqrt 2 - 1/2 the global minimisers are exactly (a,-a), (-a,a),
   a = sqrt x, where x in (0, (6/7) ln 2] solves tau e^{2x} + e^{7x/4}/2 = sqrt 2 *)
Theorem spread_phase lam eps :
  0 < lam <= 1 -> 0 <= eps -> tau lam eps < sqrt 2 - 1 / 2 ->
  exists x, 0 < x <= 6 / 7 * ln 2 /\
    tau lam eps * exp (2 * x) + exp (7 * x / 4) / 2 = sqrt 2 /\
    (forall p q, L lam eps (sqrt x) (- sqrt x) <= L lam eps p q) /\
    (forall p q, L lam eps p q = L lam eps (sqrt x) (- sqrt x) ->
        (p = sqrt x /\ q = - sqrt x) \/ (p = - sqrt x /\ q = sqrt x)).
Proof.
  intros Hl He Ht.
  pose proof (tau_nonneg lam eps Hl He) as Ht0.
  set (t := tau lam eps) in *.
  assert (HB0 : B t 0 < 0) by (rewrite B_0; lra).
  assert (Hln : 0 < 6 / 7 * ln 2) by interval.
  assert (HBx0 : 0 <= B t (6 / 7 * ln 2)).
  { rewrite B_x0. apply Rmult_le_pos; [lra | left; apply exp_pos]. }
  assert (Hroot : exists x, 0 <= x <= 6 / 7 * ln 2 /\ B t x = 0).
  { destruct HBx0 as [Hpos|Hz].
    - destruct (IVT (B t) 0 (6 / 7 * ln 2) (B_cont t) Hln HB0 Hpos) as [z [Hz1 Hz2]].
      exists z. split; assumption.
    - exists (6 / 7 * ln 2). split; [lra | now symmetry]. }
  destruct Hroot as [x [Hx HBx]].
  assert (Hx0 : 0 < x).
  { destruct (proj1 Hx) as [H|H]; [exact H | rewrite <- H in HBx; lra]. }
  (* x is the strict global minimiser of Phi t *)
  assert (Hmin : forall y, y <> x -> Phi t x < Phi t y).
  { intros y Hy. destruct (Rlt_le_dec y x) as [H|H].
    - apply Phi_down; [exact Ht0 | lra | exact H].
    - apply Phi_up; [exact Ht0 | lra | lra]. }
  assert (HminG : forall p q, Phi t x <= G t p q).
  { intros p q. destruct (Rle_lt_dec ((p - q)^2) 8) as [H8|H8].
    - apply Rle_trans with (Phi t ((p - q)^2 / 4)); [| now apply G_ge_Phi].
      destruct (Req_dec ((p - q)^2 / 4) x) as [->|Hne]; [lra | left; now apply Hmin].
    - left. apply Rlt_trans with (Phi t 0); [apply Hmin; lra | now apply G_far]. }
  pose proof sqrtPI_pos as HsP.
  assert (HlP : 0 < lam * sqrt PI) by (apply Rmult_lt_0_compat; lra).
  exists x. split; [lra|]. split; [unfold B in HBx; lra|]. split.
  - intros p q. rewrite !closed_form_bridge by lra. fold t.
    rewrite G_sym by lra.
    assert (lam * sqrt PI * Phi t x <= lam * sqrt PI * G t p q)
      by (apply Rmult_le_compat_l; [lra | apply HminG]). lra.
  - intros p q. rewrite !closed_form_bridge by lra. fold t.
    rewrite G_sym by lra. intros Heq.
    assert (HG : G t p q = Phi t x).
    { apply (Rmult_eq_reg_l (lam * sqrt PI)); lra. }
    destruct (Rle_lt_dec ((p - q)^2) 8) as [H8|H8].
    + destruct (Req_dec (p + q) 0) as [Hm|Hm].
      * destruct (Req_dec ((p - q)^2 / 4) x) as [Hxx|Hne].
        -- assert (Hs : sqrt x * sqrt x = x) by (apply sqrt_sqrt; lra).
           assert (Hq : q = - p) by lra. subst q.
           assert (Hfac : (p - sqrt x) * (p + sqrt x) = 0) by nra.
           destruct (Rmult_integral _ _ Hfac) as [H|H]; [left | right]; split; lra.
        -- exfalso. pose proof (Hmin _ Hne). pose proof (G_ge_Phi t p q H8). lra.
      * exfalso. pose proof (G_gt_Phi t p q H8 Hm).
        destruct (Req_dec ((p - q)^2 / 4) x) as [Hxx|Hne].
        -- rewrite Hxx in H. lra.
        -- pose proof (Hmin _ Hne). lra.
    + exfalso. pose proof (G_far t p q Ht0 H8). pose proof (Hmin 0). lra.
Qed.

(* the stationarity equation has at most one solution *)
Theorem root_unique t x y : 0 <= t ->
  t * exp (2 * x) + exp (7 * x / 4) / 2 = sqrt 2 ->
  t * exp (2 * y) + exp (7 * y / 4) / 2 = sqrt 2 -> x = y.
Proof.
  intros Ht Hx Hy.
  destruct (Rtotal_order x y) as [H|[H|H]]; [| exact H |].
  - pose proof (B_incr t x y Ht H). unfold B in *. lra.
  - pose proof (B_incr t y x Ht H). unfold B in *. lra.
Qed.

(* pure SIGReg / noiseless views (tau = 0): the root is exactly (6/7) ln 2 *)
Theorem pure_sigreg_root :
  0 * exp (2 * (6 / 7 * ln 2)) + exp (7 * (6 / 7 * ln 2) / 4) / 2 = sqrt 2.
Proof.
  pose proof (B_x0 0) as H. unfold B in H. lra.
Qed.

(* the optimal embedding variance never reaches the SIGReg target variance 1 *)
Theorem variance_below_one : 6 / 7 * ln 2 < 6 / 10.
Proof. interval. Qed.
