(* MAIN: sigreg_gauss_slope sigreg_gauss_slope_weak drop_direction_assembly *)
(* R2 (agent m51): deterministic core of the per-direction theorem for linear LeJEPA with
   population SIGReg on Gaussian data.  For a centred Gaussian projection of variance v,
   S = sqrt(2 pi) * st v with st as below (Gaussian integrals: written proof, R2.md step 1).
   sigreg_gauss_slope is the scalar lemma of step 2:  st v - st w > -(1 - 1/(2 sqrt 2)) (v - w)
   for 0 <= w < v, i.e. nowhere on [0, inf) does SIGReg pay more than kappa per unit of variance.
   drop_direction_assembly is the arithmetic of step 4. *)
From Coq Require Import Reals Lra Psatz.
Local Open Scope R_scope.

Definition st (v : R) : R := / sqrt (1 + 2 * v) - 2 * / sqrt (2 + v) + / sqrt 3.

Lemma sqrt_gt_1 (x : R) : 1 < x -> 1 < sqrt x.
Proof. intros H. rewrite <- sqrt_1 at 1. apply sqrt_lt_1; lra. Qed.

Lemma sqrt_ge_1 (x : R) : 1 <= x -> 1 <= sqrt x.
Proof. intros H. rewrite <- sqrt_1 at 1. apply sqrt_le_1; lra. Qed.

Theorem sigreg_gauss_slope (v w : R) :
  0 <= w -> w < v ->
  - (1 - / (2 * sqrt 2)) * (v - w) < st v - st w.
Proof.
  intros Hw Hvw. unfold st.
  set (al := sqrt (1 + 2 * v)). set (be := sqrt (1 + 2 * w)).
  set (ga := sqrt (2 + v)). set (de := sqrt (2 + w)). set (k := sqrt 2).
  assert (Hal2 : al * al = 1 + 2 * v) by (apply sqrt_sqrt; lra).
  assert (Hbe2 : be * be = 1 + 2 * w) by (apply sqrt_sqrt; lra).
  assert (Hga2 : ga * ga = 2 + v) by (apply sqrt_sqrt; lra).
  assert (Hde2 : de * de = 2 + w) by (apply sqrt_sqrt; lra).
  assert (Hk2 : k * k = 2) by (apply sqrt_sqrt; lra).
  assert (Hal : 1 < al) by (apply sqrt_gt_1; lra).
  assert (Hbe : 1 <= be) by (apply sqrt_ge_1; lra).
  assert (Hga : 1 < ga) by (apply sqrt_gt_1; lra).
  assert (Hde : 1 < de) by (apply sqrt_gt_1; lra).
  assert (Hk : 1 < k) by (apply sqrt_gt_1; lra).
  (* ga <= k * al and de <= k * be *)
  assert (Hgk : ga <= k * al).
  { unfold ga, k, al. rewrite <- sqrt_mult by lra. apply sqrt_le_1; lra. }
  assert (Hdk : de <= k * be).
  { unfold de, k, be. rewrite <- sqrt_mult by lra. apply sqrt_le_1; lra. }
  set (t := v - w). assert (Ht : 0 < t) by (unfold t; lra).
  set (A := al * be * (al + be)). set (G := ga * de * (ga + de)).
  assert (HA2 : 2 < A).
  { unfold A. assert (1 < al * be) by nra. nra. }
  assert (HG0 : 0 < G).
  { unfold G. assert (0 < ga * de) by nra. nra. }
  assert (HGA : G <= 2 * k * A).
  { unfold G, A.
    assert (H1 : ga * de <= (k * al) * (k * be)) by (apply Rmult_le_compat; lra).
    assert (H2 : ga + de <= k * al + k * be) by lra.
    assert (H3 : ga * de * (ga + de) <= (k * al) * (k * be) * (k * al + k * be)).
    { apply Rmult_le_compat; nra. }
    replace (2 * k * (al * be * (al + be))) with ((k * k) * k * (al * be * (al + be))) by (rewrite Hk2; ring).
    replace (k * k * k * (al * be * (al + be))) with (k * al * (k * be) * (k * al + k * be)) by ring.
    exact H3. }
  (* exact difference identities *)
  assert (Hid1 : / al - / be = - (2 * t) * / A).
  { unfold A, t.
    replace (2 * (v - w)) with (al * al - be * be) by lra.
    field. repeat split; lra. }
  assert (Hid2 : 2 * / de - 2 * / ga = 2 * t * / G).
  { unfold G, t.
    replace (v - w) with (ga * ga - de * de) by lra.
    field. repeat split; lra. }
  set (X := / A) in *. set (Y := / G) in *. set (c := / (2 * k)).
  assert (HX0 : 0 < X) by (unfold X; apply Rinv_0_lt_compat; lra).
  assert (HX : X < / 2).
  { unfold X. apply Rinv_lt_contravar; nra. }
  assert (Hc0 : 0 < c) by (unfold c; apply Rinv_0_lt_compat; lra).
  assert (Hc : c < / 2).
  { unfold c. apply Rinv_lt_contravar; nra. }
  assert (HY : c * X <= Y).
  { unfold c, X, Y. rewrite <- Rinv_mult.
    apply Rinv_le_contravar; [exact HG0 | lra]. }
  (* goal = t * (1 - c - 2 X + 2 Y) > 0 *)
  assert (Hgoal : / al - 2 * / ga + / sqrt 3 - (/ be - 2 * / de + / sqrt 3) + (1 - c) * t
                  = t * (1 - c - 2 * X + 2 * Y)).
  { replace (/ al - 2 * / ga + / sqrt 3 - (/ be - 2 * / de + / sqrt 3))
      with ((/ al - / be) + (2 * / de - 2 * / ga)) by ring.
    rewrite Hid1, Hid2. ring. }
  assert (Hpos : 0 < t * (1 - c - 2 * X + 2 * Y)).
  { apply Rmult_lt_0_compat; [exact Ht | ].
    assert (0 < (1 - c) * (1 - 2 * X)) by (apply Rmult_lt_0_compat; lra).
    nra. }
  fold t. lra.
Qed.

Corollary sigreg_gauss_slope_weak (v w : R) :
  0 <= w -> w <= v ->
  - (1 - / (2 * sqrt 2)) * (v - w) <= st v - st w.
Proof.
  intros Hw Hvw. destruct (Req_dec w v) as [->|Hne].
  - lra.
  - left. apply sigreg_gauss_slope; lra.
Qed.

(* Step 4 of R2.md.  c2 = |W Sigma p|^2, r = 2t - t^2 in [0,1].  Lp, Lp' are the prediction
   losses and Sg, Sg' the SIGReg values at W and W_t.  From the two exact facts
   Lp - Lp' = r * mu * c2 and Sg - Sg' >= - kappa * r * c2 / d (strict when c2 > 0, r > 0):
   L(W) - L(W_t) >= r * (a mu - b kappa / d) * c2, and L(W_t) < L(W) at or above threshold. *)
Theorem drop_direction_assembly (a b d kappa mu r c2 Lp Lp' Sg Sg' : R) :
  0 < a -> 0 < b -> 0 < d -> 0 <= r -> 0 <= c2 ->
  Lp - Lp' = r * mu * c2 ->
  (- kappa * r * c2 / d <= Sg - Sg' ->
     r * (a * mu - b * kappa / d) * c2 <= (a * Lp + b * Sg) - (a * Lp' + b * Sg')) /\
  (- kappa * r * c2 / d < Sg - Sg' -> b * kappa / d <= a * mu ->
     a * Lp' + b * Sg' < a * Lp + b * Sg).
Proof.
  intros Ha Hb Hd Hr Hc2 HLp.
  assert (E1 : a * Lp - a * Lp' = a * (r * mu * c2)) by (rewrite <- HLp; ring).
  assert (E2 : b * (- kappa * r * c2 / d) = - (r * (b * kappa / d) * c2)) by (field; lra).
  split.
  - intros HS.
    assert (H4 : b * (- kappa * r * c2 / d) <= b * (Sg - Sg')) by (apply Rmult_le_compat_l; lra).
    replace (r * (a * mu - b * kappa / d) * c2) with (a * (r * mu * c2) - r * (b * kappa / d) * c2) by ring.
    lra.
  - intros HS Hthr.
    assert (H4 : b * (- kappa * r * c2 / d) < b * (Sg - Sg')) by (apply Rmult_lt_compat_l; lra).
    assert (H5 : 0 <= r * c2) by (apply Rmult_le_pos; lra).
    assert (H6 : (b * kappa / d) * (r * c2) <= (a * mu) * (r * c2)) by (apply Rmult_le_compat_r; lra).
    assert (E3 : a * (r * mu * c2) = (a * mu) * (r * c2)) by ring.
    assert (E4 : r * (b * kappa / d) * c2 = (b * kappa / d) * (r * c2)) by ring.
    lra.
Qed.
