(* MAIN: sigreg_pointwise_core one_minus_cos_le two_point_cf_defect two_point_pointwise gauss_slice_ineq gauss_slice_sharp hgr_step collapse_bound collapse_threshold collapse_witness *)
(* R1 (agent m79): deterministic core of the collapse phase-boundary theorem.
   Notation of R1.md: gam = exp(-t^2/2) in (0,1]; psi(t) = a + i b is a characteristic
   function; V is a variance; tau = int t^2 gam (1-gam) w(dt).
   What is NOT formalised here: measure theory (existence of conditional expectations, integration
   of the pointwise inequality in t and over the sphere, dominated convergence in part (D)) and the
   Gaussian integral tau = sqrt(2 pi) - sqrt(pi)/2. *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

(* ---- Step A2 of the proof: the pointwise inequality behind Part (A).
   For psi = a + i b with |psi| <= 1 and 1 - |psi|^2 <= V t^2, and gam in [0,1]:
   |psi - gam|^2 - (1 - gam)^2 >= - V t^2 (1 - gam). *)
Lemma sigreg_pointwise_core (a b gam V t : R) :
  0 <= gam <= 1 ->
  1 - (a * a + b * b) <= V * (t * t) ->
  - (V * (t * t)) * (1 - gam) <= (a - gam) * (a - gam) + b * b - (1 - gam) * (1 - gam).
Proof.
  intros [Hg0 Hg1] Hv.
  assert (H1 : 0 <= gam * ((1 - a) * (1 - a) + b * b)).
  { apply Rmult_le_pos; [exact Hg0 | ].
    pose proof (Rle_0_sqr (1 - a)) as Q1. pose proof (Rle_0_sqr b) as Q2. unfold Rsqr in Q1, Q2. lra. }
  assert (H2 : (1 - (a * a + b * b)) * (1 - gam) <= (V * (t * t)) * (1 - gam)).
  { apply Rmult_le_compat_r; lra. }
  nra.
Qed.

(* ---- Step A1: 1 - cos x <= x^2/2 for every real x. *)
Lemma abs_sin_le (y : R) : 0 <= y -> sin y <= y /\ - y <= sin y.
Proof.
  intros Hy. destruct (Rle_lt_or_eq_dec 0 y Hy) as [Hpos | Heq].
  - split.
    + left. apply sin_lt_x. exact Hpos.
    + destruct (Rle_dec y 1) as [Hle | Hgt].
      * assert (0 <= sin y). { apply sin_ge_0; [lra | ]. pose proof PI_RGT_0. pose proof PI2_1. unfold PI2 in *. lra. }
        lra.
      * pose proof (SIN_bound y) as [Hlo _]. lra.
  - subst y. rewrite sin_0. lra.
Qed.

Lemma sin_sqr_le (y : R) : sin y * sin y <= y * y.
Proof.
  destruct (Rle_dec 0 y) as [Hy | Hy].
  - destruct (abs_sin_le y Hy) as [H1 H2]. nra.
  - assert (Hy' : 0 <= - y) by lra.
    destruct (abs_sin_le (- y) Hy') as [H1 H2].
    rewrite sin_neg in H1, H2. nra.
Qed.

Lemma one_minus_cos_le (x : R) : 1 - cos x <= x * x / 2.
Proof.
  replace x with (2 * (x / 2)) at 1 by field.
  rewrite cos_2a_sin.
  pose proof (sin_sqr_le (x / 2)). nra.
Qed.

(* ---- Step A1 for a two-point law p delta_{y1} + (1-p) delta_{y2} (two futures):
   1 - |psi(t)|^2 <= Var * t^2 with Var = p (1-p) (y1-y2)^2. *)
Lemma two_point_cf_defect (p y1 y2 t : R) :
  0 <= p <= 1 ->
  1 - ((p * cos (t * y1) + (1 - p) * cos (t * y2)) * (p * cos (t * y1) + (1 - p) * cos (t * y2))
       + (p * sin (t * y1) + (1 - p) * sin (t * y2)) * (p * sin (t * y1) + (1 - p) * sin (t * y2)))
  <= (p * (1 - p) * ((y1 - y2) * (y1 - y2))) * (t * t).
Proof.
  intros [Hp0 Hp1].
  pose proof (sin2_cos2 (t * y1)) as E1. unfold Rsqr in E1.
  pose proof (sin2_cos2 (t * y2)) as E2. unfold Rsqr in E2.
  pose proof (cos_minus (t * y1) (t * y2)) as E3.
  pose proof (one_minus_cos_le (t * y1 - t * y2)) as E4.
  assert (Hpp : 0 <= p * (1 - p)) by nra.
  assert (E5 : p * (1 - p) * (1 - cos (t * y1 - t * y2))
               <= p * (1 - p) * ((t * y1 - t * y2) * (t * y1 - t * y2) / 2)).
  { apply Rmult_le_compat_l; lra. }
  rewrite E3 in E5.
  set (c1 := cos (t * y1)) in *. set (c2 := cos (t * y2)) in *.
  set (s1 := sin (t * y1)) in *. set (s2 := sin (t * y2)) in *.
  nra.
Qed.

(* Part (A), pointwise in t, for every two-point law (uncentred, unequal weights allowed). *)
Lemma two_point_pointwise (p y1 y2 t gam : R) :
  0 <= p <= 1 -> 0 <= gam <= 1 ->
  - ((p * (1 - p) * ((y1 - y2) * (y1 - y2))) * (t * t)) * (1 - gam)
  <= (p * cos (t * y1) + (1 - p) * cos (t * y2) - gam) * (p * cos (t * y1) + (1 - p) * cos (t * y2) - gam)
     + (p * sin (t * y1) + (1 - p) * sin (t * y2)) * (p * sin (t * y1) + (1 - p) * sin (t * y2))
     - (1 - gam) * (1 - gam).
Proof.
  intros Hp Hg.
  apply sigreg_pointwise_core; [exact Hg | apply two_point_cf_defect; exact Hp].
Qed.

(* ---- Part (A) after integration, Gaussian laws N(0,s), population window:
   S(N(0,s))/sqrt(2 pi) = 1/sqrt(1+2s) - 2/sqrt(2+s) + 1/sqrt 3 and tau/sqrt(2 pi) = 1 - 1/(2 sqrt 2).
   Claim: S(N(0,s)) >= S(delta_0) - tau s for all s >= 0. *)
Lemma inv_sqrt_facts (u : R) : 0 < u -> 0 < / sqrt u /\ (/ sqrt u) * (/ sqrt u) * u = 1.
Proof.
  intros Hu. assert (Hs : 0 < sqrt u) by (apply sqrt_lt_R0; exact Hu).
  split.
  - apply Rinv_0_lt_compat. exact Hs.
  - assert (E : sqrt u * sqrt u = u) by (apply sqrt_sqrt; lra).
    rewrite <- E at 3. field. lra.
Qed.

Lemma gauss_slice_small (s : R) : 0 <= s <= 1 / 5 ->
  1 - 2 / sqrt 2 <= / sqrt (1 + 2 * s) - 2 / sqrt (2 + s) + (1 - / (2 * sqrt 2)) * s.
Proof.
  intros [Hs0 Hs1].
  destruct (inv_sqrt_facts (1 + 2 * s)) as [HA HA2]; [lra | ].
  destruct (inv_sqrt_facts (2 + s)) as [HB HB2]; [lra | ].
  destruct (inv_sqrt_facts 2) as [HR HR2]; [lra | ].
  set (A := / sqrt (1 + 2 * s)) in *.
  set (B := / sqrt (2 + s)) in *.
  set (r := / sqrt 2) in *.
  replace (2 / sqrt 2) with (2 * r) by (unfold r; field; apply Rgt_not_eq, sqrt_lt_R0; lra).
  replace (2 / sqrt (2 + s)) with (2 * B) by (unfold B; field; apply Rgt_not_eq, sqrt_lt_R0; lra).
  replace (/ (2 * sqrt 2)) with (r / 2) by (unfold r; field; apply Rgt_not_eq, sqrt_lt_R0; lra).
  (* r = 1/sqrt 2: r^2 = 1/2, so r <= 3/4 *)
  assert (Hr : r <= 3 / 4) by nra.
  (* lower bound A >= 1 - s + s^2 *)
  set (pp := 1 - s + s * s).
  assert (Hpp : 0 < pp) by (unfold pp; nra).
  assert (Hpoly1 : pp * pp * (1 + 2 * s) <= 1).
  { unfold pp.
    assert (K : s * s * (1 - 4 * s + 3 * (s * s) - 2 * (s * s * s)) >= 0).
    { assert (0 <= s * s) by nra.
      assert (0 <= 1 - 4 * s + 3 * (s * s) - 2 * (s * s * s)) by nra.
      nra. }
    nra. }
  assert (HAp : pp <= A).
  { destruct (Rle_dec pp A) as [H | H]; [exact H | exfalso].
    assert (HAlt : A < pp) by lra.
    assert (A * A < pp * pp) by nra.
    assert (A * A * (1 + 2 * s) < pp * pp * (1 + 2 * s)) by (apply Rmult_lt_compat_r; lra).
    lra. }
  (* upper bound B <= r (1 - s/4 + 3 s^2/32) *)
  set (qq := 1 - s / 4 + 3 * (s * s) / 32).
  assert (Hqq : 0 < qq) by (unfold qq; nra).
  assert (Hpoly2 : 2 <= qq * qq * (2 + s)).
  { unfold qq. nra. }
  assert (HBq : B <= r * qq).
  { destruct (Rle_dec B (r * qq)) as [H | H]; [exact H | exfalso].
    assert (HBgt : r * qq < B) by lra.
    assert (0 < r * qq) by (apply Rmult_lt_0_compat; lra).
    assert (H1 : (r * qq) * (r * qq) < B * B) by nra.
    assert (H2 : (r * qq) * (r * qq) * (2 + s) < B * B * (2 + s)) by (apply Rmult_lt_compat_r; lra).
    assert (H3 : (r * qq) * (r * qq) * (2 + s) = (r * r * 2) * (qq * qq * (2 + s)) / 2) by field.
    assert (H4 : r * r * 2 = 1) by lra.
    rewrite H3, H4 in H2. lra. }
  unfold pp, qq in *.
  assert (0 <= s * s) by nra.
  assert (0 <= s * s * (3 / 4 - r)) by (apply Rmult_le_pos; lra).
  nra.
Qed.

Lemma gauss_slice_ineq (s : R) : 0 <= s ->
  1 - 2 / sqrt 2 <= / sqrt (1 + 2 * s) - 2 / sqrt (2 + s) + (1 - / (2 * sqrt 2)) * s.
Proof.
  intros Hs.
  destruct (Rle_dec s (1 / 5)) as [H1 | H1].
  - apply gauss_slice_small; lra.
  - destruct (Rle_dec s 3) as [H2 | H2].
    + assert (Hs' : 1 / 5 <= s <= 3) by lra.
      interval with (i_bisect s, i_taylor s, i_degree 5, i_depth 30).
    + assert (Hs3 : 3 < s) by lra.
      assert (HA : 0 < / sqrt (1 + 2 * s)) by (apply Rinv_0_lt_compat, sqrt_lt_R0; lra).
      assert (Hsq : 2 <= sqrt (2 + s)).
      { rewrite <- (sqrt_square 2) at 1 by lra. apply sqrt_le_1; lra. }
      assert (HB : 2 / sqrt (2 + s) <= 1).
      { apply Rmult_le_reg_r with (sqrt (2 + s)); [lra | ].
        unfold Rdiv. rewrite Rmult_assoc, Rinv_l by lra. lra. }
      assert (Hc : 3 / 5 <= 1 - / (2 * sqrt 2)) by interval.
      assert (Hr : - 1 / 2 <= 1 - 2 / sqrt 2) by interval.
      assert (Hr' : 1 - 2 / sqrt 2 <= 0) by interval.
      assert (3 / 5 * s <= (1 - / (2 * sqrt 2)) * s) by (apply Rmult_le_compat_r; lra).
      lra.
Qed.

(* Optimality of tau on the Gaussian family: for any smaller slope c the bound fails near s = 0. *)
Lemma gauss_slice_sharp (c : R) : c < 1 - / (2 * sqrt 2) ->
  exists s, 0 < s /\
    / sqrt (1 + 2 * s) - 2 / sqrt (2 + s) + c * s < 1 - 2 / sqrt 2.
Proof.
  intros Hc.
  set (c0 := 1 - / (2 * sqrt 2)) in *.
  assert (Hc0 : c0 <= 1) by (unfold c0; interval).
  set (e := Rmin ((c0 - c) / 4) (1 / 10)).
  assert (He0 : 0 < e) by (unfold e; apply Rmin_pos; lra).
  assert (He1 : e <= (c0 - c) / 4) by (unfold e; apply Rmin_l).
  assert (He2 : e <= 1 / 10) by (unfold e; apply Rmin_r).
  exists e. split; [exact He0 | ].
  (* f(s) = 1/sqrt(1+2s) - 2/sqrt(2+s) + c0 s - (1 - 2/sqrt 2) <= 2 s^2 on [0,1/10] *)
  assert (Hf : / sqrt (1 + 2 * e) - 2 / sqrt (2 + e) + c0 * e - (1 - 2 / sqrt 2) <= 2 * e * e).
  { destruct (inv_sqrt_facts (1 + 2 * e)) as [HA HA2]; [lra | ].
    destruct (inv_sqrt_facts (2 + e)) as [HB HB2]; [lra | ].
    destruct (inv_sqrt_facts 2) as [HR HR2]; [lra | ].
    unfold c0.
    set (A := / sqrt (1 + 2 * e)) in *.
    set (B := / sqrt (2 + e)) in *.
    set (r := / sqrt 2) in *.
    replace (2 / sqrt 2) with (2 * r) by (unfold r; field; apply Rgt_not_eq, sqrt_lt_R0; lra).
    replace (2 / sqrt (2 + e)) with (2 * B) by (unfold B; field; apply Rgt_not_eq, sqrt_lt_R0; lra).
    replace (/ (2 * sqrt 2)) with (r / 2) by (unfold r; field; apply Rgt_not_eq, sqrt_lt_R0; lra).
    assert (Hr : r <= 3 / 4) by nra.
    (* A <= 1 - e + 3 e^2/2 *)
    set (pp := 1 - e + 3 * (e * e) / 2).
    assert (Hpp : 0 < pp) by (unfold pp; nra).
    assert (Hpoly1 : 1 <= pp * pp * (1 + 2 * e)).
    { unfold pp.
      assert (K : 0 <= e * e * e * (5 - 15 / 4 * e + 9 / 2 * (e * e))).
      { apply Rmult_le_pos; [ | nra].
        apply Rmult_le_pos; [nra | lra]. }
      nra. }
    assert (HAp : A <= pp).
    { destruct (Rle_dec A pp) as [H | H]; [exact H | exfalso].
      assert (HAgt : pp < A) by lra.
      assert (pp * pp < A * A) by nra.
      assert (pp * pp * (1 + 2 * e) < A * A * (1 + 2 * e)) by (apply Rmult_lt_compat_r; lra).
      lra. }
    (* B >= r (1 - e/4) *)
    set (qq := 1 - e / 4).
    assert (Hqq : 0 < qq) by (unfold qq; lra).
    assert (Hpoly2 : qq * qq * (2 + e) <= 2).
    { unfold qq.
      assert (K : 0 <= e * e * (3 / 8 - e / 16)) by (apply Rmult_le_pos; nra).
      nra. }
    assert (HBq : r * qq <= B).
    { destruct (Rle_dec (r * qq) B) as [H | H]; [exact H | exfalso].
      assert (HBlt : B < r * qq) by lra.
      assert (H1 : B * B < (r * qq) * (r * qq)) by nra.
      assert (H2 : B * B * (2 + e) < (r * qq) * (r * qq) * (2 + e)) by (apply Rmult_lt_compat_r; lra).
      assert (H3 : (r * qq) * (r * qq) * (2 + e) = (r * r * 2) * (qq * qq * (2 + e)) / 2) by field.
      assert (H4 : r * r * 2 = 1) by lra.
      rewrite H3, H4 in H2. lra. }
    unfold pp, qq in *.
    nra. }
  assert (Hlin : (c - c0) * e <= - 4 * e * e).
  { assert (c - c0 <= - 4 * e) by lra. nra. }
  nra.
Qed.

(* ---- Step B1 (maximal correlation): if v = Var E[b|x], w = Var b and the sup-definition of rho gives
   v <= rho sqrt(v) sqrt(w), then v <= rho^2 w. *)
Lemma hgr_step (v w rho : R) :
  0 <= v -> 0 <= w -> 0 <= rho ->
  v <= rho * sqrt v * sqrt w -> v <= rho * rho * w.
Proof.
  intros Hv Hw Hrho H.
  assert (Ev : sqrt v * sqrt v = v) by (apply sqrt_sqrt; exact Hv).
  assert (Ew : sqrt w * sqrt w = w) by (apply sqrt_sqrt; exact Hw).
  assert (Hsv : 0 <= sqrt v) by apply sqrt_pos.
  assert (Hsw : 0 <= sqrt w) by apply sqrt_pos.
  destruct (Rle_lt_or_eq_dec 0 (sqrt v) Hsv) as [Hpos | Hzero].
  - assert (H1 : sqrt v <= rho * sqrt w).
    { apply Rmult_le_reg_r with (sqrt v); [exact Hpos | ]. nra. }
    assert (0 <= rho * sqrt w) by (apply Rmult_le_pos; lra).
    nra.
  - assert (v = 0) by nra. subst v.
    assert (0 <= rho * rho) by nra.
    assert (0 <= rho * rho * w) by (apply Rmult_le_pos; lra). lra.
Qed.

(* ---- Part (B): assembling the two bounds.
   L = prediction loss, T = tr Cov f(x), Sg = sphere-averaged SIGReg, Sg0 = its value at collapse. *)
Lemma collapse_bound (alpha beta d rho tau L Sg Sg0 T : R) :
  0 < alpha -> 0 < beta -> 0 < d ->
  (1 - rho * rho) * T <= L ->
  Sg0 - tau * (T / d) <= Sg ->
  beta * Sg0 + (alpha * (1 - rho * rho) - beta * tau / d) * T <= alpha * L + beta * Sg.
Proof.
  intros Ha Hb Hd HL HR.
  assert (H1 : alpha * ((1 - rho * rho) * T) <= alpha * L) by (apply Rmult_le_compat_l; lra).
  assert (H2 : beta * (Sg0 - tau * (T / d)) <= beta * Sg) by (apply Rmult_le_compat_l; lra).
  assert (E : beta * (Sg0 - tau * (T / d)) = beta * Sg0 - beta * tau / d * T) by (field; lra).
  lra.
Qed.

(* ---- Part (C): on the collapse side of the threshold, J >= J(collapse). *)
Lemma collapse_threshold (alpha beta d rho tau L Sg Sg0 T : R) :
  0 < alpha -> 0 < beta -> 0 < d -> 0 <= T ->
  (1 - rho * rho) * T <= L ->
  Sg0 - tau * (T / d) <= Sg ->
  beta * tau <= alpha * d * (1 - rho * rho) ->
  beta * Sg0 <= alpha * L + beta * Sg.
Proof.
  intros Ha Hb Hd HT HL HR Hthr.
  pose proof (collapse_bound alpha beta d rho tau L Sg Sg0 T Ha Hb Hd HL HR) as HB.
  assert (H0 : 0 <= alpha * (1 - rho * rho) - beta * tau / d).
  { assert (E : alpha * (1 - rho * rho) - beta * tau / d
                = (alpha * d * (1 - rho * rho) - beta * tau) / d) by (field; lra).
    rewrite E. apply Rmult_le_pos; [lra | left; apply Rinv_0_lt_compat; exact Hd]. }
  assert (0 <= (alpha * (1 - rho * rho) - beta * tau / d) * T) by (apply Rmult_le_pos; lra).
  lra.
Qed.

(* ---- Part (D), final algebra: if the witness family satisfies
   J(eps) <= J0 + eps^2 (alpha (1-rho^2) - beta tau/d) + C eps^4 for small eps
   (the form the remainder takes under finite fourth moments), then below the threshold some eps
   gives J(eps) < J0. *)
Lemma collapse_witness (alpha beta d rho tau C : R) :
  0 < d -> 0 <= C ->
  alpha * d * (1 - rho * rho) < beta * tau ->
  exists eps, 0 < eps /\
    eps * eps * (alpha * (1 - rho * rho) - beta * tau / d) + C * (eps * eps * eps * eps) < 0.
Proof.
  intros Hd HC Hthr.
  set (k := beta * tau / d - alpha * (1 - rho * rho)).
  assert (Hk : 0 < k).
  { unfold k.
    assert (E : beta * tau / d - alpha * (1 - rho * rho)
                = (beta * tau - alpha * d * (1 - rho * rho)) / d) by (field; lra).
    rewrite E. apply Rmult_lt_0_compat; [lra | apply Rinv_0_lt_compat; exact Hd]. }
  (* choose eps^2 = k / (2 (C + 1)) via eps = sqrt of it *)
  set (q := k / (2 * (C + 1))).
  assert (Hq : 0 < q) by (unfold q; apply Rmult_lt_0_compat; [lra | apply Rinv_0_lt_compat; lra]).
  exists (sqrt q). split; [apply sqrt_lt_R0; exact Hq | ].
  assert (Eq : sqrt q * sqrt q = q) by (apply sqrt_sqrt; lra).
  replace (sqrt q * sqrt q * sqrt q * sqrt q) with ((sqrt q * sqrt q) * (sqrt q * sqrt q)) by ring.
  rewrite Eq.
  replace (alpha * (1 - rho * rho) - beta * tau / d) with (- k) by (unfold k; ring).
  assert (HCq : C * q <= k / 2).
  { unfold q.
    assert (E : C * (k / (2 * (C + 1))) = (k / 2) * (C / (C + 1))) by (field; lra).
    rewrite E.
    assert (C / (C + 1) <= 1).
    { apply Rmult_le_reg_r with (C + 1); [lra | ].
      unfold Rdiv. rewrite Rmult_assoc, Rinv_l by lra. lra. }
    assert (0 <= k / 2) by lra.
    nra. }
  nra.
Qed.
