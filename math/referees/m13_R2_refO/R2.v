(* MAIN: trap_nonneg trap_local_min escape_small_w no_predictor_collapse_iff_global q_lower_bound trap_core_matrix_level vic_trap vic_escape *)
(* Deterministic core of R2 (scalar case n = d = 1 in full, plus the trace-level step of the
   general proof).  s = Var(x) = Var(x') > 0, rho = Corr(x, x'), encoder z = w x, predictor p.
   E (p w x - w x')^2 = s w^2 (p^2 - 2 p rho + 1). *)
From Coq Require Import Reals Lra Psatz.
Local Open Scope R_scope.

Definition q (rho p : R) : R := p * p - 2 * p * rho + 1.

(* coding-rate objective with learned predictor, n = d = 1 *)
Definition F (s rho mu alpha w p : R) : R :=
  s * (w * w) * q rho p - mu / 2 * ln (1 + alpha * (s * (w * w))).

(* VICReg-type (moments-only, squared) objective, n = d = 1 *)
Definition FV (s rho lam w p : R) : R :=
  s * (w * w) * q rho p + lam * ((s * (w * w) - 1) * (s * (w * w) - 1)).

Lemma ln_le_sub1 (y : R) : 0 < y -> ln y <= y - 1.
Proof.
  intros Hy.
  destruct (Rle_or_lt (ln y) (y - 1)) as [H|H]; [exact H|].
  exfalso.
  pose proof (exp_ineq1_le (y - 1)) as H1.
  pose proof (exp_increasing _ _ H) as H2.
  rewrite (exp_ln y Hy) in H2. lra.
Qed.

(* ln(1+x) >= x/(1+x) for x >= 0 *)
Lemma ln_lower (x : R) : 0 <= x -> x / (1 + x) <= ln (1 + x).
Proof.
  intros Hx.
  assert (Hy : 0 < / (1 + x)) by (apply Rinv_0_lt_compat; lra).
  pose proof (ln_le_sub1 _ Hy) as H.
  rewrite ln_Rinv in H by lra.
  assert (E : / (1 + x) - 1 = - (x / (1 + x))) by (field; lra).
  lra.
Qed.

Lemma sq_nonneg (x : R) : 0 <= x * x.
Proof. apply Rle_0_sqr. Qed.

Lemma sw2_nonneg (s w : R) : 0 < s -> 0 <= s * (w * w).
Proof. intros. apply Rmult_le_pos; [lra|]. nra. Qed.

(* (1) On the set { p : q(p) >= mu*alpha/2 } the objective is >= 0 for EVERY w. *)
Theorem trap_nonneg (s rho mu alpha w p : R) :
  0 < s -> 0 < mu -> 0 < alpha -> mu * alpha / 2 <= q rho p ->
  0 <= F s rho mu alpha w p.
Proof.
  intros Hs Hmu Ha Hq. unfold F.
  pose proof (sw2_nonneg s w Hs) as Ht.
  remember (s * (w * w)) as t eqn:Et.
  assert (Hy : 0 < 1 + alpha * t) by nra.
  pose proof (ln_le_sub1 _ Hy) as Hln.
  assert (H1 : mu / 2 * ln (1 + alpha * t) <= mu / 2 * (alpha * t)).
  { apply Rmult_le_compat_l; lra. }
  assert (H2 : 0 <= t * (q rho p - mu * alpha / 2)).
  { apply Rmult_le_pos; lra. }
  remember (q rho p) as qq. nra.
Qed.

Lemma F_zero (s rho mu alpha p : R) : F s rho mu alpha 0 p = 0.
Proof.
  unfold F. replace (1 + alpha * (s * (0 * 0))) with 1 by ring. rewrite ln_1. ring.
Qed.

(* (2) Complete collapse (w = 0) with predictor p0 is a local minimiser whenever
   q(p0) > mu*alpha/2: there is a neighbourhood |p - p0| < delta, w arbitrary, on which
   F >= F(0, p0) = 0. *)
Theorem trap_local_min (s rho mu alpha p0 : R) :
  0 < s -> 0 < mu -> 0 < alpha -> mu * alpha / 2 < q rho p0 ->
  exists delta, 0 < delta /\
    forall w p, Rabs (p - p0) < delta ->
      F s rho mu alpha 0 p0 <= F s rho mu alpha w p.
Proof.
  intros Hs Hmu Ha Hq.
  set (B := 2 * Rabs p0 + 2 * Rabs rho + 1).
  assert (HB : 1 <= B) by (unfold B; pose proof (Rabs_pos p0); pose proof (Rabs_pos rho); lra).
  set (g := q rho p0 - mu * alpha / 2).
  assert (Hg : 0 < g) by (unfold g; lra).
  exists (Rmin 1 (g / B)). split.
  - apply Rmin_glb_lt; [lra|]. apply Rdiv_lt_0_compat; lra.
  - intros w p Hp. rewrite F_zero. apply trap_nonneg; try assumption.
    assert (Hd1 : Rabs (p - p0) < 1) by (eapply Rlt_le_trans; [exact Hp|apply Rmin_l]).
    assert (Hd2 : Rabs (p - p0) < g / B) by (eapply Rlt_le_trans; [exact Hp|apply Rmin_r]).
    assert (Hd3 : Rabs (p - p0) * B < g).
    { assert (E : g = g / B * B) by (field; lra). rewrite E.
      apply Rmult_lt_compat_r; lra. }
    (* q p - q p0 = (p - p0) (p + p0 - 2 rho) *)
    assert (Hid : q rho p - q rho p0 = (p - p0) * (p + p0 - 2 * rho)) by (unfold q; ring).
    assert (Hfac : Rabs (p + p0 - 2 * rho) <= B).
    { unfold B.
      replace (p + p0 - 2 * rho) with ((p - p0) + (2 * p0 + - (2 * rho))) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      assert (Rabs (2 * p0 + - (2 * rho)) <= 2 * Rabs p0 + 2 * Rabs rho).
      { eapply Rle_trans; [apply Rabs_triang|].
        rewrite Rabs_Ropp. rewrite !Rabs_mult. rewrite (Rabs_pos_eq 2) by lra. lra. }
      lra. }
    assert (Hprod : Rabs ((p - p0) * (p + p0 - 2 * rho)) <= Rabs (p - p0) * B).
    { rewrite Rabs_mult. apply Rmult_le_compat_l; [apply Rabs_pos|exact Hfac]. }
    pose proof (Rle_abs (- ((p - p0) * (p + p0 - 2 * rho)))) as Hneg.
    rewrite Rabs_Ropp in Hneg.
    unfold g in Hd3. lra.
Qed.

(* (3) Escape: wherever q(p) < mu*alpha/2, every sufficiently small w <> 0 gives F < 0.
   With p = rho (q = 1 - rho^2) this shows the trap is not global when 1 - rho^2 < mu*alpha/2;
   with p = 1 (identity predictor, q = 2(1-rho)) it shows that WITHOUT a predictor collapse
   is not a local minimum when 2(1-rho) < mu*alpha/2. *)
Theorem escape_small_w (s rho mu alpha w p : R) :
  0 < s -> 0 < mu -> 0 < alpha -> 0 <= q rho p -> q rho p < mu * alpha / 2 ->
  w <> 0 -> q rho p * (alpha * (s * (w * w))) < mu * alpha / 2 - q rho p ->
  F s rho mu alpha w p < 0.
Proof.
  intros Hs Hmu Ha Hq0 Hq Hw Hsmall. unfold F.
  assert (Ht : 0 < s * (w * w)).
  { apply Rmult_lt_0_compat; [lra|]. nra. }
  remember (s * (w * w)) as t eqn:Et.
  remember (q rho p) as c eqn:Ec.
  assert (Hx : 0 <= alpha * t) by nra.
  pose proof (ln_lower _ Hx) as Hln.
  assert (Hpos : 0 < 1 + alpha * t) by lra.
  assert (H1 : mu / 2 * (alpha * t / (1 + alpha * t)) <= mu / 2 * ln (1 + alpha * t)).
  { apply Rmult_le_compat_l; lra. }
  assert (H2 : c * t < mu / 2 * (alpha * t / (1 + alpha * t))).
  { assert (E : mu / 2 * (alpha * t / (1 + alpha * t)) = (mu * alpha / 2 * t) / (1 + alpha * t))
      by (field; lra).
    rewrite E. apply Rmult_lt_reg_r with (1 + alpha * t); [exact Hpos|].
    assert (E2 : mu * alpha / 2 * t / (1 + alpha * t) * (1 + alpha * t) = mu * alpha / 2 * t)
      by (field; lra).
    rewrite E2.
    assert (Hk : 0 < t * (mu * alpha / 2 - c - c * (alpha * t))) by (apply Rmult_lt_0_compat; lra).
    nra. }
  lra.
Qed.

(* (4) Without a predictor (p = 1): collapse is a local minimiser iff it is a global one.
   Global branch: if 2(1-rho) >= mu*alpha/2 then F(w,1) >= 0 for all w;
   otherwise every small w <> 0 has F(w,1) < 0. *)
Theorem no_predictor_collapse_iff_global (s rho mu alpha : R) :
  0 < s -> 0 < mu -> 0 < alpha -> rho <= 1 ->
  (mu * alpha / 2 <= 2 * (1 - rho) -> forall w, 0 <= F s rho mu alpha w 1) /\
  (2 * (1 - rho) < mu * alpha / 2 ->
     forall w, w <> 0 ->
       2 * (1 - rho) * (alpha * (s * (w * w))) < mu * alpha / 2 - 2 * (1 - rho) ->
       F s rho mu alpha w 1 < 0).
Proof.
  intros Hs Hmu Ha Hrho.
  assert (Eq : q rho 1 = 2 * (1 - rho)) by (unfold q; ring).
  split.
  - intros H w. apply trap_nonneg; try assumption. rewrite Eq. exact H.
  - intros H w Hw Hsm. apply escape_small_w; try assumption; rewrite Eq; lra.
Qed.

(* (5) scalar version of kappa(P) >= gamma (1 + sigma_min(P)^2) *)
Theorem q_lower_bound (rho k p : R) :
  - k <= rho <= k -> (1 - k) * (1 + p * p) <= q rho p.
Proof.
  intros [H1 H2]. unfold q.
  destruct (Rle_or_lt 0 p) as [Hp|Hp].
  - assert (p * rho <= p * k) by (apply Rmult_le_compat_l; lra).
    assert (0 <= k * ((p - 1) * (p - 1))) by (apply Rmult_le_pos; [lra|apply sq_nonneg]).
    nra.
  - assert ((- p) * (- rho) <= (- p) * k) by (apply Rmult_le_compat_l; lra).
    assert (0 <= k * ((p + 1) * (p + 1))) by (apply Rmult_le_pos; [lra|apply sq_nonneg]).
    nra.
Qed.

(* (6) trace-level step of the general (matrix) proof: if the prediction loss L and
   tau = tr(W Sigma W^T) >= 0 satisfy L >= gamma (1 + sig2) tau, and the log-det term
   satisfies logdet <= alpha tau, then the objective is >= (gamma(1+sig2) - mu alpha/2) tau,
   hence >= 0 when gamma (1 + sig2) >= mu alpha / 2. *)
Theorem trap_core_matrix_level (L tau logdet gamma sig2 mu alpha : R) :
  0 < mu -> 0 <= tau ->
  gamma * (1 + sig2) * tau <= L -> logdet <= alpha * tau ->
  (gamma * (1 + sig2) - mu * alpha / 2) * tau <= L - mu / 2 * logdet
  /\ (mu * alpha / 2 <= gamma * (1 + sig2) -> 0 <= L - mu / 2 * logdet).
Proof.
  intros Hmu Htau HL Hld.
  assert (H1 : mu / 2 * logdet <= mu / 2 * (alpha * tau)) by (apply Rmult_le_compat_l; lra).
  split; [nra|].
  intros Hg.
  assert (0 <= (gamma * (1 + sig2) - mu * alpha / 2) * tau) by (apply Rmult_le_pos; lra).
  nra.
Qed.

(* (7) VICReg-type regulariser, n = d = 1: same trap (value lam at w = 0) and same escape. *)
Theorem vic_trap (s rho lam w p : R) :
  0 < s -> 0 < lam -> 2 * lam <= q rho p ->
  FV s rho lam 0 p = lam /\ lam <= FV s rho lam w p.
Proof.
  intros Hs Hl Hq. unfold FV. split; [ring|].
  pose proof (sw2_nonneg s w Hs) as Ht.
  remember (s * (w * w)) as t eqn:Et. remember (q rho p) as c eqn:Ec.
  assert (0 <= t * (c - 2 * lam)) by (apply Rmult_le_pos; lra).
  assert (0 <= lam * (t * t)) by (apply Rmult_le_pos; [lra|apply sq_nonneg]).
  nra.
Qed.

Theorem vic_escape (s rho lam w p : R) :
  0 < s -> 0 < lam -> q rho p < 2 * lam -> w <> 0 ->
  lam * (s * (w * w)) < 2 * lam - q rho p ->
  FV s rho lam w p < lam.
Proof.
  intros Hs Hl Hq Hw Hsm. unfold FV.
  assert (Ht : 0 < s * (w * w)) by (apply Rmult_lt_0_compat; [lra|nra]).
  remember (s * (w * w)) as t eqn:Et. remember (q rho p) as c eqn:Ec.
  assert (0 < t * (2 * lam - c - lam * t)) by (apply Rmult_lt_0_compat; lra).
  nra.
Qed.
