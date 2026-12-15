(* MAIN: J_sym_eq closed_form_stationary stationary_global_min_sym collapse_global_min_sym not_collapse_deriv symmetrise far_bound global_min_all_encoders collapse_all_encoders pop_scale_all_encoders *)
(* LeJEPA on a binary latent with a scalar embedding: deterministic core.
   al = f(+1), be = f(-1) are the two embedding values.
   c  = (prediction weight) * (flip probability) >= 0,  nu = SIGReg weight > 0,
   k  = 1 - 1/N in [0,1]  (k = 1 is the population objective).
   J is the closed form of  c*(al-be)^2 + nu * (1/N) E[EP_N]  derived in R1.md (Steps 1-3). *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

Definition a := sqrt (2 * PI) / 2.
Definition sp := sqrt PI.
Definition C0 := sqrt (2 * PI / 3).

Definition J (c nu k al be : R) : R :=
  c * (al - be) ^ 2
  + nu * (a * (2 - k) + a * k * exp (- (al - be) ^ 2 / 2)
          - sp * (exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4)) + C0).

Definition Jsym (c nu k v : R) : R :=
  4 * c * v + nu * (a * (2 - k) + a * k * exp (- 2 * v) - 2 * sp * exp (- v / 4) + C0).

Lemma sp_pos : 0 < sp.
Proof. unfold sp. apply sqrt_lt_R0. apply PI_RGT_0. Qed.

Lemma a_sp : a = sqrt 2 * sp / 2.
Proof.
  unfold a, sp. rewrite sqrt_mult; [reflexivity | lra | ].
  left; apply PI_RGT_0.
Qed.

Lemma sqrt2_bounds : 1.4142 < sqrt 2 < 1.4143.
Proof. split; interval. Qed.

Lemma sqrt2_sq : sqrt 2 * sqrt 2 = 2.
Proof. apply sqrt_sqrt; lra. Qed.

(* symmetric encoders: al = d, be = -d, v = d^2 *)
Lemma J_sym_eq (c nu k d : R) : J c nu k d (- d) = Jsym c nu k (d ^ 2).
Proof.
  unfold J, Jsym.
  replace (- (d - - d) ^ 2 / 2) with (- 2 * d ^ 2) by field.
  replace (- (- d) ^ 2 / 4) with (- d ^ 2 / 4) by field.
  ring.
Qed.

Lemma tangent8 (r : R) : 0 <= r -> 8 * r - 7 <= r ^ 8.
Proof.
  intros Hr.
  assert (H : r ^ 8 - 8 * r + 7 =
              (r - 1) ^ 2 * (r ^ 6 + 2 * r ^ 5 + 3 * r ^ 4 + 4 * r ^ 3 + 5 * r ^ 2 + 6 * r + 7))
    by ring.
  assert (H2 : 0 <= (r - 1) ^ 2) by apply pow2_ge_0.
  assert (H3 : 0 <= r ^ 6 + 2 * r ^ 5 + 3 * r ^ 4 + 4 * r ^ 3 + 5 * r ^ 2 + 6 * r + 7).
  { assert (0 <= r ^ 6) by (apply pow_le; lra).
    assert (0 <= r ^ 5) by (apply pow_le; lra).
    assert (0 <= r ^ 4) by (apply pow_le; lra).
    assert (0 <= r ^ 3) by (apply pow_le; lra).
    assert (0 <= r ^ 2) by (apply pow_le; lra).
    lra. }
  assert (H4 := Rmult_le_pos _ _ H2 H3). lra.
Qed.

Lemma exp8 (v : R) : exp (- 2 * v) = exp (- v / 4) ^ 8.
Proof. simpl. rewrite Rmult_1_r. repeat rewrite <- exp_plus. f_equal. field. Qed.

(* closed-form stationary point: v = (4/7) ln (2 sqrt2 k) *)
Lemma closed_form_stationary (k : R) : 0 < k ->
  let v := 4 / 7 * ln (2 * sqrt 2 * k) in
  8 * a * k * exp (- 2 * v) - 2 * sp * exp (- v / 4) = 0.
Proof.
  intros Hk v.
  assert (Hs := sqrt2_bounds).
  assert (Hpos : 0 < 2 * sqrt 2 * k) by nra.
  replace (- 2 * v) with (- v / 4 + - ln (2 * sqrt 2 * k)) by (unfold v; field).
  rewrite exp_plus, exp_Ropp, exp_ln by exact Hpos.
  rewrite a_sp.
  field. split; lra.
Qed.

(* a stationary point of Jsym is its global minimiser (convexity in x = exp(-v/4)) *)
Lemma stationary_global_min_sym (c nu k v0 : R) :
  0 <= c -> 0 <= nu -> 0 <= k ->
  nu * (8 * a * k * exp (- 2 * v0) - 2 * sp * exp (- v0 / 4)) = 16 * c ->
  forall v, Jsym c nu k v0 <= Jsym c nu k v.
Proof.
  intros Hc Hnu Hk Hst v. unfold Jsym.
  set (r := exp (- (v - v0) / 4)).
  assert (Hr : 0 < r) by apply exp_pos.
  assert (H1 : exp (- v / 4) = exp (- v0 / 4) * r).
  { unfold r. rewrite <- exp_plus. f_equal. lra. }
  assert (H8 : exp (- 2 * v) = exp (- 2 * v0) * r ^ 8).
  { rewrite (exp8 v), (exp8 v0), H1. ring. }
  rewrite H8, H1.
  set (X8 := exp (- 2 * v0)) in *. set (x0 := exp (- v0 / 4)) in *.
  assert (HX8 : 0 < X8) by apply exp_pos.
  assert (Hx0 : 0 < x0) by apply exp_pos.
  assert (Hv : 4 * (1 - r) <= v - v0).
  { assert (H := exp_ineq1_le (- (v - v0) / 4)). fold r in H. lra. }
  assert (Ht := tangent8 r (Rlt_le _ _ Hr)).
  assert (Ha : 0 < a). { rewrite a_sp. assert (Hs := sqrt2_bounds). assert (Hp := sp_pos). nra. }
  (* 4c(v - v0) >= 16 c (1-r) *)
  assert (E1 : 16 * c * (1 - r) <= 4 * c * (v - v0)) by nra.
  assert (E2 : 0 <= nu * a * k * X8 * (r ^ 8 - (8 * r - 7))).
  { apply Rmult_le_pos; [ | lra ].
    apply Rmult_le_pos; [ | lra ].
    apply Rmult_le_pos; [ | lra ].
    apply Rmult_le_pos; lra. }
  assert (E3 : 16 * c * (1 - r) = nu * (8 * a * k * X8 - 2 * sp * x0) * (1 - r))
    by (rewrite Hst; ring).
  nra.
Qed.

(* exact collapse condition, symmetric encoders *)
Lemma collapse_global_min_sym (c nu k : R) :
  0 <= c -> 0 <= nu -> 0 <= k ->
  sp * nu * (2 * sqrt 2 * k - 1) <= 8 * c ->
  forall v, 0 <= v -> Jsym c nu k 0 <= Jsym c nu k v.
Proof.
  intros Hc Hnu Hk Hcond v Hv. unfold Jsym.
  rewrite (exp8 v).
  replace (- 2 * 0) with 0 by ring. replace (- 0 / 4) with 0 by field.
  rewrite exp_0.
  set (r := exp (- v / 4)).
  assert (Hr : 0 < r) by apply exp_pos.
  assert (Hr1 : r <= 1).
  { unfold r. rewrite <- exp_0. destruct Hv as [Hv| <-].
    - left. apply exp_increasing. lra.
    - right. f_equal. field. }
  assert (Hv4 : 4 * (1 - r) <= v).
  { assert (H := exp_ineq1_le (- v / 4)). fold r in H. lra. }
  assert (Ht := tangent8 r (Rlt_le _ _ Hr)).
  assert (Ha : 0 < a). { rewrite a_sp. assert (Hs := sqrt2_bounds). assert (Hp := sp_pos). nra. }
  assert (E1 : 16 * c * (1 - r) <= 4 * c * v) by nra.
  assert (E2 : 0 <= nu * a * k * (r ^ 8 - (8 * r - 7))).
  { apply Rmult_le_pos; [ | lra ].
    apply Rmult_le_pos; [ | lra ].
    apply Rmult_le_pos; lra. }
  assert (E3 : 0 <= (8 * c - sp * nu * (2 * sqrt 2 * k - 1)) * (1 - r))
    by (apply Rmult_le_pos; lra).
  rewrite a_sp in *. nra.
Qed.

(* converse: when the collapse condition fails, v = 0 has strictly negative slope *)
Lemma not_collapse_deriv (c nu k : R) :
  is_derive (Jsym c nu k) 0 (4 * c - nu * sp * (2 * sqrt 2 * k - 1) / 2) /\
  (8 * c < sp * nu * (2 * sqrt 2 * k - 1) ->
   4 * c - nu * sp * (2 * sqrt 2 * k - 1) / 2 < 0).
Proof.
  split.
  - unfold Jsym. auto_derive; [exact I | ].
    replace (-2 * 0) with 0 by ring. replace (- 0 * / 4) with 0 by field.
    rewrite exp_0, a_sp. field.
  - intros H. lra.
Qed.

(* ---------- reduction of arbitrary encoders to symmetric ones ---------- *)

Lemma nondecr_from_deriv (f f' : R -> R) (y : R) :
  0 <= y ->
  (forall t, 0 <= t <= y -> is_derive f t (f' t)) ->
  (forall t, 0 <= t <= y -> 0 <= f' t) ->
  f 0 <= f y.
Proof.
  intros Hy Hd Hpos.
  destruct (Req_dec y 0) as [->|Hne]; [lra|].
  assert (Hlt : 0 < y) by lra.
  destruct (MVT_cor2 f f' 0 y Hlt) as [t [Ht1 Ht2]].
  - intros t Ht. apply is_derive_Reals. apply Hd; exact Ht.
  - assert (0 <= f' t) by (apply Hpos; lra). nra.
Qed.

Definition Gf (y : R) := y * (exp y + exp (- y)) - (exp y - exp (- y)).

Lemma Gf_nonneg (y : R) : 0 <= y -> 0 <= Gf y.
Proof.
  intros Hy.
  replace 0 with (Gf 0) at 1 by (unfold Gf; rewrite Ropp_0, exp_0; ring).
  apply (nondecr_from_deriv Gf (fun t => t * (exp t - exp (- t)))); [exact Hy | | ].
  - intros t _. unfold Gf. auto_derive; [exact I | ring].
  - intros t [Ht _]. apply Rmult_le_pos; [exact Ht | ].
    destruct Ht as [Ht| <-].
    + assert (exp (- t) < exp t) by (apply exp_increasing; lra). lra.
    + rewrite Ropp_0. lra.
Qed.

Lemma cosh_bound_pos (y : R) : 0 <= y -> exp (- y ^ 2 / 2) * (exp y + exp (- y)) <= 2.
Proof.
  intros Hy.
  pose (H := fun t => - (exp (- t ^ 2 / 2) * (exp t + exp (- t)))).
  assert (H0 : H 0 = -2).
  { unfold H. replace (- 0 ^ 2 / 2) with 0 by field. rewrite Ropp_0, exp_0. ring. }
  assert (Hm : H 0 <= H y).
  { apply (nondecr_from_deriv H (fun t => exp (- t ^ 2 / 2) * Gf t)); [exact Hy | | ].
    - intros t _. unfold H, Gf. auto_derive; [exact I | ].
      replace (- (t * (t * 1)) * / 2) with (- t ^ 2 / 2) by field. field.
    - intros t [Ht _]. apply Rmult_le_pos; [left; apply exp_pos | apply Gf_nonneg; exact Ht]. }
  unfold H in Hm at 2. lra.
Qed.

Lemma cosh_bound (y : R) : exp y + exp (- y) <= 2 * exp (y ^ 2 / 2).
Proof.
  assert (Hpos : forall z, 0 <= z -> exp z + exp (- z) <= 2 * exp (z ^ 2 / 2)).
  { intros z Hz. assert (H := cosh_bound_pos z Hz).
    assert (He : exp (z ^ 2 / 2) * exp (- z ^ 2 / 2) = 1).
    { rewrite <- exp_plus. replace (z ^ 2 / 2 + - z ^ 2 / 2) with 0 by field. apply exp_0. }
    assert (Hp := exp_pos (z ^ 2 / 2)).
    assert (Hq : exp (z ^ 2 / 2) * (exp (- z ^ 2 / 2) * (exp z + exp (- z))) <= exp (z ^ 2 / 2) * 2)
      by (apply Rmult_le_compat_l; lra).
    rewrite <- Rmult_assoc, He in Hq. lra. }
  destruct (Rle_dec 0 y) as [Hy|Hy].
  - apply Hpos; exact Hy.
  - assert (H := Hpos (- y) ltac:(lra)).
    rewrite Ropp_involutive in H.
    replace ((- y) ^ 2) with (y ^ 2) in H by ring. lra.
Qed.

(* near case: |al - be| <= 2 sqrt 2  ==> centring never hurts *)
Lemma symmetrise (al be : R) :
  (al - be) ^ 2 <= 8 ->
  exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4) <= 2 * exp (- ((al - be) ^ 2 / 4) / 4).
Proof.
  intros Hd.
  set (m := (al + be) / 2). set (d := (al - be) / 2).
  assert (E1 : exp (- al ^ 2 / 4) = exp (- (m ^ 2 + d ^ 2) / 4) * exp (- (m * d / 2))).
  { rewrite <- exp_plus. f_equal. unfold m, d. field. }
  assert (E2 : exp (- be ^ 2 / 4) = exp (- (m ^ 2 + d ^ 2) / 4) * exp (m * d / 2)).
  { rewrite <- exp_plus. f_equal. unfold m, d. field. }
  rewrite E1, E2.
  assert (Hc := cosh_bound (m * d / 2)).
  assert (Hp := exp_pos (- (m ^ 2 + d ^ 2) / 4)).
  assert (Hle : exp (- (m ^ 2 + d ^ 2) / 4) * (2 * exp ((m * d / 2) ^ 2 / 2))
                <= 2 * exp (- ((al - be) ^ 2 / 4) / 4)).
  { rewrite (Rmult_comm _ (2 * _)), Rmult_assoc, <- exp_plus.
    apply Rmult_le_compat_l; [lra | ].
    assert (Harg : (m * d / 2) ^ 2 / 2 + - (m ^ 2 + d ^ 2) / 4 <= - ((al - be) ^ 2 / 4) / 4).
    { replace ((al - be) ^ 2 / 4) with (d ^ 2) by (unfold d; field).
      assert (Hd2 : d ^ 2 <= 2) by (unfold d; lra).
      assert (0 <= m ^ 2) by apply pow2_ge_0.
      assert (0 <= m ^ 2 * (2 - d ^ 2)) by (apply Rmult_le_pos; lra).
      replace ((m * d / 2) ^ 2 / 2 + - (m ^ 2 + d ^ 2) / 4)
        with (- d ^ 2 / 4 - m ^ 2 * (2 - d ^ 2) / 8) by field.
      lra. }
    destruct Harg as [Hlt | Heq].
    - left. apply exp_increasing. exact Hlt.
    - right. rewrite Heq. reflexivity. }
  assert (Hmul : exp (- (m ^ 2 + d ^ 2) / 4) * (exp (m * d / 2) + exp (- (m * d / 2)))
                 <= exp (- (m ^ 2 + d ^ 2) / 4) * (2 * exp ((m * d / 2) ^ 2 / 2)))
    by (apply Rmult_le_compat_l; lra).
  lra.
Qed.

(* far case: |al - be| >= 2 sqrt 2 *)
Lemma exp_le_mono (x y : R) : x <= y -> exp x <= exp y.
Proof. intros [H| ->]; [left; apply exp_increasing; exact H | right; reflexivity]. Qed.

Lemma far_1d (p : R) : 0 <= p <= 14143 / 10000 ->
  exp (- p ^ 2 / 4) + exp (- (2828 / 1000 - p) ^ 2 / 4) <= 5 / 4.
Proof. intros Hp. interval with (i_bisect p, i_taylor p). Qed.

Lemma far_half (al be : R) :
  al ^ 2 <= be ^ 2 -> 8 <= (al - be) ^ 2 ->
  exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4) <= 5 / 4.
Proof.
  intros Hord Hfar.
  destruct (Rle_dec 2 (al ^ 2)) as [Hbig | Hsmall].
  - assert (H1 : exp (- al ^ 2 / 4) <= exp (- 1 / 2)) by (apply exp_le_mono; lra).
    assert (H2 : exp (- be ^ 2 / 4) <= exp (- 1 / 2)) by (apply exp_le_mono; lra).
    assert (H3 : 2 * exp (- 1 / 2) <= 5 / 4) by interval.
    lra.
  - set (p := Rabs al). set (q := Rabs be). set (w := Rabs (al - be)).
    assert (Hp0 : 0 <= p) by apply Rabs_pos.
    assert (Hq0 : 0 <= q) by apply Rabs_pos.
    assert (Hw0 : 0 <= w) by apply Rabs_pos.
    assert (Hp2 : p ^ 2 = al ^ 2) by (unfold p; apply pow2_abs).
    assert (Hq2 : q ^ 2 = be ^ 2) by (unfold q; apply pow2_abs).
    assert (Hw2 : w ^ 2 = (al - be) ^ 2) by (unfold w; apply pow2_abs).
    assert (Htri : w <= p + q).
    { unfold w, p, q. unfold Rminus.
      eapply Rle_trans; [apply Rabs_triang | ]. rewrite Rabs_Ropp. lra. }
    assert (Hw : 2828 / 1000 <= w) by nra.
    assert (Hp : p <= 14143 / 10000) by nra.
    assert (Hq : 2828 / 1000 - p <= q) by lra.
    assert (Hq' : (2828 / 1000 - p) ^ 2 <= q ^ 2) by nra.
    assert (H2 : exp (- be ^ 2 / 4) <= exp (- (2828 / 1000 - p) ^ 2 / 4))
      by (apply exp_le_mono; lra).
    assert (H1 := far_1d p (conj Hp0 Hp)).
    replace (al ^ 2) with (p ^ 2) by exact Hp2. lra.
Qed.

Lemma far_bound (al be : R) :
  8 <= (al - be) ^ 2 -> exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4) <= 5 / 4.
Proof.
  intros Hfar.
  destruct (Rle_dec (al ^ 2) (be ^ 2)) as [H | H].
  - apply far_half; assumption.
  - rewrite Rplus_comm. apply far_half; [lra | ].
    replace ((be - al) ^ 2) with ((al - be) ^ 2) by ring. exact Hfar.
Qed.

Lemma J_ge_sym (c nu k al be : R) :
  0 <= nu -> (al - be) ^ 2 <= 8 ->
  Jsym c nu k ((al - be) ^ 2 / 4) <= J c nu k al be.
Proof.
  intros Hnu Hd. unfold J, Jsym.
  assert (Hs := symmetrise al be Hd).
  assert (Hp := sp_pos).
  replace (- 2 * ((al - be) ^ 2 / 4)) with (- (al - be) ^ 2 / 2) by field.
  assert (E : 0 <= nu * (sp * (2 * exp (- ((al - be) ^ 2 / 4) / 4)
                               - (exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4))))).
  { apply Rmult_le_pos; [exact Hnu | apply Rmult_le_pos; lra]. }
  nra.
Qed.

Lemma far_not_min (c nu k al be : R) :
  0 <= c -> 0 < nu -> 0 <= k <= 1 -> 8 <= (al - be) ^ 2 ->
  Jsym c nu k 0 < J c nu k al be.
Proof.
  intros Hc Hnu Hk Hfar. unfold J, Jsym.
  replace (- 2 * 0) with 0 by ring. replace (- 0 / 4) with 0 by field.
  rewrite exp_0.
  assert (Hb := far_bound al be Hfar).
  assert (Hp := sp_pos). assert (Hs := sqrt2_bounds).
  assert (He := exp_pos (- (al - be) ^ 2 / 2)).
  assert (Ha : 0 < a) by (rewrite a_sp; nra).
  assert (Ha1 : a <= 70715 / 100000 * sp) by (rewrite a_sp; nra).
  assert (Hak0 : a * k <= a * 1) by (apply Rmult_le_compat_l; lra).
  assert (Hak : a * k <= 70715 / 100000 * sp) by lra.
  assert (E0 : 0 <= c * (al - be) ^ 2) by (apply Rmult_le_pos; [lra | apply pow2_ge_0]).
  assert (E1 : 0 <= a * k * exp (- (al - be) ^ 2 / 2)).
  { apply Rmult_le_pos; [apply Rmult_le_pos; lra | lra]. }
  assert (E2 : sp * (exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4)) <= sp * (5 / 4))
    by (apply Rmult_le_compat_l; lra).
  assert (E3 : 0 < a * (2 - k) + a * k * exp (- (al - be) ^ 2 / 2)
                   - sp * (exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4)) + C0
                   - (a * (2 - k) + a * k * 1 - 2 * sp * 1 + C0)) by nra.
  assert (E4 := Rmult_lt_0_compat _ _ Hnu E3).
  match goal with |- ?L < ?R =>
    assert (Eq : R - L = c * (al - be) ^ 2
       + nu * (a * (2 - k) + a * k * exp (- (al - be) ^ 2 / 2)
                   - sp * (exp (- al ^ 2 / 4) + exp (- be ^ 2 / 4)) + C0
                   - (a * (2 - k) + a * k * 1 - 2 * sp * 1 + C0))) by ring end.
  lra.
Qed.

(* MAIN THEOREM (deterministic core): a stationary symmetric point is the global
   minimum of J over ALL pairs (al, be), i.e. over all encoders of the binary latent. *)
Theorem global_min_all_encoders (c nu k v0 : R) :
  0 <= c -> 0 < nu -> 0 <= k <= 1 ->
  nu * (8 * a * k * exp (- 2 * v0) - 2 * sp * exp (- v0 / 4)) = 16 * c ->
  forall al be, Jsym c nu k v0 <= J c nu k al be.
Proof.
  intros Hc Hnu Hk Hst al be.
  assert (Hsym := stationary_global_min_sym c nu k v0 Hc (Rlt_le _ _ Hnu) (proj1 Hk) Hst).
  destruct (Rle_dec ((al - be) ^ 2) 8) as [Hnear | Hfar].
  - eapply Rle_trans; [apply Hsym | apply J_ge_sym; lra].
  - eapply Rle_trans; [apply (Hsym 0) | ].
    left. apply far_not_min; lra.
Qed.

(* exact collapse condition over all encoders *)
Theorem collapse_all_encoders (c nu k : R) :
  0 <= c -> 0 < nu -> 0 <= k <= 1 ->
  sp * nu * (2 * sqrt 2 * k - 1) <= 8 * c ->
  forall al be, J c nu k 0 0 <= J c nu k al be.
Proof.
  intros Hc Hnu Hk Hcond al be.
  assert (E : J c nu k 0 (- 0) = Jsym c nu k (0 ^ 2)) by apply J_sym_eq.
  replace (0 ^ 2) with 0 in E by ring. replace (- 0) with 0 in E by ring.
  rewrite E.
  destruct (Rle_dec ((al - be) ^ 2) 8) as [Hnear | Hfar].
  - eapply Rle_trans; [ | apply J_ge_sym; lra].
    apply collapse_global_min_sym; try lra.
    assert (0 <= (al - be) ^ 2) by apply pow2_ge_0. lra.
  - left. apply far_not_min; lra.
Qed.

(* pure SIGReg (c = 0), population (k = 1): the optimum over all encoders is the
   symmetric two-point embedding with variance (6/7) ln 2 *)
Theorem pop_scale_all_encoders (nu : R) : 0 < nu ->
  forall al be, Jsym 0 nu 1 (6 / 7 * ln 2) <= J 0 nu 1 al be.
Proof.
  intros Hnu al be.
  assert (Hv : 6 / 7 * ln 2 = 4 / 7 * ln (2 * sqrt 2 * 1)).
  { assert (Hs := sqrt2_bounds).
    replace (2 * sqrt 2 * 1) with (2 * sqrt 2) by ring.
    rewrite ln_mult by lra.
    assert (Hl : ln 2 = 2 * ln (sqrt 2)).
    { rewrite <- (sqrt2_sq) at 1. rewrite ln_mult by lra. ring. }
    lra. }
  apply global_min_all_encoders; try lra.
  assert (H := closed_form_stationary 1 ltac:(lra)). cbv zeta in H.
  rewrite Hv. rewrite H. ring.
Qed.
