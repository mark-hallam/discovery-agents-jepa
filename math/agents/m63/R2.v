(* MAIN: c0_k0 SG_derivative SG_slope_bound SG_slope_strict curvature_bound slope_upper_caseB window_top window_A window_B caseA_assembly *)
(* R2: SIGReg directions compete (Gaussian linear LeJEPA).  Deterministic core:
   h(s) = S_G(s)/sqrt(2 pi) = 1/sqrt(1+2s) - 2/sqrt(2+s) + 1/sqrt 3,  S_G(s) = S(N(0,s)).
   - SG_derivative, SG_slope_bound, SG_slope_strict:  h' = dh  and  dh(s) >= -k0  (> for s > 0),
     k0 = 1 - 2^{-3/2} = c0/sqrt(2 pi): the marginal SIGReg drive is largest at complete collapse.
   - curvature_bound: h'' >= kap on [0, 6/25]; slope_upper_caseB: the integrated consequence.
   - window_top, window_A, window_B, caseA_assembly: the numerical conditions of the explicit
     counterexample (a in [0.77, 0.81], q = 6/25).                                            *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

Definition s2p : R := sqrt (2 * PI).
Definition sp : R := sqrt PI.
Definition c0 : R := s2p - sp / 2.
Definition S0 : R := s2p - 2 * sp + sqrt (2 * PI / 3).
Definition k0 : R := 1 - / (sqrt 2) ^ 3.
Definition h (s : R) : R := / sqrt (1 + 2 * s) - 2 / sqrt (2 + s) + / sqrt 3.
Definition dh (s : R) : R := - / (sqrt (1 + 2 * s)) ^ 3 + / (sqrt (2 + s)) ^ 3.
Definition ddh (s : R) : R := 3 / (sqrt (1 + 2 * s)) ^ 5 - (3 / 2) / (sqrt (2 + s)) ^ 5.
Definition q : R := 6 / 25.
Definition kap : R := 3 / (sqrt (1 + 2 * q)) ^ 5 - (3 / 2) / (sqrt 2) ^ 5.

Theorem SG_derivative : forall s : R, 0 <= s -> is_derive h s (dh s).
Proof.
  intros s Hs. unfold h, dh.
  assert (A : 0 < sqrt (1 + 2 * s)) by (apply sqrt_lt_R0; lra).
  assert (B : 0 < sqrt (2 + s)) by (apply sqrt_lt_R0; lra).
  auto_derive.
  - repeat split; lra.
  - field. split; lra.
Qed.

(* c0 = sqrt(2 pi) * k0 *)
Theorem c0_k0 : c0 = s2p * k0.
Proof.
  unfold c0, k0, s2p, sp.
  assert (P : 0 < PI) by exact PI_RGT_0.
  rewrite (sqrt_mult 2 PI) by lra.
  assert (S2 : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  assert (S2p : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  set (c := sqrt 2) in *.
  replace (c ^ 3) with (2 * c) by (rewrite <- S2; ring).
  field. lra.
Qed.

Lemma slope_core : forall s : R, 0 <= s ->
  (1 - / (sqrt (1 + 2 * s)) ^ 3) * k0 <= dh s + k0.
Proof.
  intros s Hs. unfold dh, k0.
  assert (A : 1 <= sqrt (1 + 2 * s)).
  { rewrite <- sqrt_1 at 1. apply sqrt_le_1; lra. }
  assert (B : 0 < sqrt (2 + s)) by (apply sqrt_lt_R0; lra).
  assert (C : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (D : sqrt (2 + s) <= sqrt 2 * sqrt (1 + 2 * s)).
  { rewrite <- sqrt_mult by lra. apply sqrt_le_1; lra. }
  set (a := sqrt (1 + 2 * s)) in *. set (b := sqrt (2 + s)) in *. set (c := sqrt 2) in *.
  assert (D3 : b ^ 3 <= (c * a) ^ 3).
  { apply pow_incr. split; lra. }
  assert (E : / (c * a) ^ 3 <= / b ^ 3).
  { apply Rinv_le_contravar; [apply pow_lt; exact B | exact D3]. }
  assert (F : / (c * a) ^ 3 = / c ^ 3 * / a ^ 3).
  { rewrite Rpow_mult_distr. apply Rinv_mult. }
  rewrite F in E. nra.
Qed.

Theorem SG_slope_bound : forall s : R, 0 <= s -> - k0 <= dh s.
Proof.
  intros s Hs. pose proof (slope_core s Hs) as H.
  assert (A : 1 <= sqrt (1 + 2 * s)).
  { rewrite <- sqrt_1 at 1. apply sqrt_le_1; lra. }
  assert (A3 : 1 <= (sqrt (1 + 2 * s)) ^ 3).
  { set (a := sqrt (1 + 2 * s)) in *. assert (1 <= a * a) by nra. simpl. nra. }
  pose proof (Rinv_le_contravar 1 _ Rlt_0_1 A3) as I. rewrite Rinv_1 in I.
  assert (K : 0 < k0) by (unfold k0; interval).
  nra.
Qed.

Theorem SG_slope_strict : forall s : R, 0 < s -> - k0 < dh s.
Proof.
  intros s Hs. pose proof (slope_core s (Rlt_le _ _ Hs)) as H.
  assert (A : 1 < sqrt (1 + 2 * s)).
  { rewrite <- sqrt_1 at 1. apply sqrt_lt_1; lra. }
  assert (A3 : 1 < (sqrt (1 + 2 * s)) ^ 3).
  { set (a := sqrt (1 + 2 * s)) in *. assert (1 < a * a) by nra. simpl. nra. }
  pose proof (Rinv_1_lt_contravar 1 _ (Rle_refl 1) A3) as I. rewrite Rinv_1 in I.
  assert (K : 0 < k0) by (unfold k0; interval).
  nra.
Qed.

Theorem curvature_bound : forall x : R, 0 <= x <= q -> kap <= ddh x.
Proof.
  intros x [Hx0 Hxq]. unfold kap, ddh, q in *.
  assert (A : 0 < sqrt (1 + 2 * x)) by (apply sqrt_lt_R0; lra).
  assert (A' : sqrt (1 + 2 * x) <= sqrt (1 + 2 * (6 / 25))) by (apply sqrt_le_1; lra).
  assert (B : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (B' : sqrt 2 <= sqrt (2 + x)) by (apply sqrt_le_1; lra).
  assert (P1 : (sqrt (1 + 2 * x)) ^ 5 <= (sqrt (1 + 2 * (6 / 25))) ^ 5) by (apply pow_incr; lra).
  assert (P2 : (sqrt 2) ^ 5 <= (sqrt (2 + x)) ^ 5) by (apply pow_incr; lra).
  assert (I1 : / (sqrt (1 + 2 * (6 / 25))) ^ 5 <= / (sqrt (1 + 2 * x)) ^ 5).
  { apply Rinv_le_contravar; [apply pow_lt; exact A | exact P1]. }
  assert (I2 : / (sqrt (2 + x)) ^ 5 <= / (sqrt 2) ^ 5).
  { apply Rinv_le_contravar; [apply pow_lt; exact B | exact P2]. }
  unfold Rdiv. lra.
Qed.

(* -S_G'(x) <= c0 - sqrt(2 pi) kap min(x,q) at the two places the proof uses it:
   (i) the value at q itself is below the line; (ii) for x >= 1 the slope dh is >= 0.     *)
Theorem slope_upper_caseB :
  (- k0 + kap * q <= dh q) /\ (0 < kap) /\ (kap * q < k0) /\
  (forall x : R, 1 <= x -> 0 <= dh x) /\ (forall x : R, 0 <= x <= 1 -> 0 < ddh x).
Proof.
  split; [unfold k0, kap, dh, q; interval|]. split; [unfold kap, q; interval|]. split; [unfold kap, k0, q; interval|]. split.
  - intros x Hx. unfold dh.
    assert (B : 0 < sqrt (2 + x)) by (apply sqrt_lt_R0; lra).
    assert (D : sqrt (2 + x) <= sqrt (1 + 2 * x)) by (apply sqrt_le_1; lra).
    assert (P : (sqrt (2 + x)) ^ 3 <= (sqrt (1 + 2 * x)) ^ 3) by (apply pow_incr; lra).
    assert (I : / (sqrt (1 + 2 * x)) ^ 3 <= / (sqrt (2 + x)) ^ 3).
    { apply Rinv_le_contravar; [apply pow_lt; exact B | exact P]. }
    lra.
  - intros x Hx. unfold ddh. interval with (i_bisect x, i_depth 20).
Qed.

Theorem window_top : 81 / 100 < c0 / 2.
Proof. unfold c0, s2p, sp. interval. Qed.

Theorem window_A : forall a : R, 77 / 100 <= a -> (c0 - a) * q < S0 / 2.
Proof.
  intros a Ha.
  assert (H : (c0 - 77 / 100) * q < S0 / 2) by (unfold c0, S0, s2p, sp, q; interval).
  unfold q in *. lra.
Qed.

Theorem window_B : forall a : R, 77 / 100 <= a -> 0 < a - c0 / 2 + s2p * kap * q / 8.
Proof.
  intros a Ha.
  assert (H : 0 < 77 / 100 - c0 / 2 + s2p * kap * q / 8) by (unfold c0, s2p, sp, kap, q; interval).
  lra.
Qed.

(* Case A of the counterexample: both eigenvalues c2 <= c1 <= q of the embedding covariance.
   Phi is the SIGReg value; the hypothesis on Phi is the tangent bound Phi >= S0 - c0 (c1+c2)/2. *)
Theorem caseA_assembly : forall a c1 c2 Phi : R,
  77 / 100 <= a -> a <= c0 / 2 -> 0 <= c2 <= c1 -> c1 <= q ->
  S0 - c0 * (c1 + c2) / 2 <= Phi ->
  S0 / 2 < a * c2 + Phi.
Proof.
  intros a c1 c2 Phi Ha Ha2 [Hc2 Hc12] Hc1 HPhi.
  pose proof (window_A a Ha) as WA.
  assert (T : (c0 / 2 - a) * c2 <= (c0 / 2 - a) * c1) by (apply Rmult_le_compat_l; lra).
  assert (U : (c0 - a) * c1 <= (c0 - a) * q) by (apply Rmult_le_compat_l; lra).
  nra.
Qed.
