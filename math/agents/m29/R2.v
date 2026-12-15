(* MAIN: h_doubling kernel_identity kernel_bound cN_pos batch_one_kernel batch_tangent_assembly *)
(* R2: the expected finite-batch SIGReg statistic (Gaussian window, batch size N).

   Written theorem: T_N(Y) - T_N(0) = E g_N(V) + N sqrt(pi) K(Y), V = Y - Y', K(Y) >= 0, where
       g_N(v) = N sqrt(pi) (1 - exp(-v^2/4)) - (N-1) sqrt(2 pi) (1 - exp(-v^2/2)).
   This file proves the deterministic core that remains after the Gaussian integrals are evaluated:
   - kernel_identity / kernel_bound:  for N >= 2 and every real v,
         g_N(v) >= - (c_N / 2) v^2,   c_N = sqrt(pi) ((N-1) sqrt 2 - N/2),
     with the exact remainder (N-1) sqrt 2 (e^{-x}-1)^2 + (2 sqrt 2 (N-1) - N) h(x), x = v^2/4;
   - cN_pos: c_N > 0 for N >= 2;
   - batch_one_kernel: for N = 1 the difference 2 sqrt(pi) (1 - exp(-y^2/4)) is >= 0;
   - batch_tangent_assembly: from the three expectations to T_N(Y) >= T_N(0) - c_N Var(Y). *)
From Coq Require Import Reals Lra Psatz.
Local Open Scope R_scope.

Definition h (x : R) : R := exp (- x) - 1 + x.

Lemma h_nonneg (x : R) : 0 <= h x.
Proof. unfold h. pose proof (exp_ineq1_le (- x)). lra. Qed.

(* h(2x) - 2 h(x) = (exp(-x) - 1)^2 *)
Lemma h_doubling (x : R) : h (2 * x) - 2 * h x = (exp (- x) - 1) * (exp (- x) - 1).
Proof.
  unfold h. replace (- (2 * x)) with (- x + - x) by ring. rewrite exp_plus. ring.
Qed.

Lemma sqrt2_bounds : 7 / 5 < sqrt 2 /\ sqrt 2 * sqrt 2 = 2.
Proof.
  assert (H2 : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  split; [|exact H2].
  assert (0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  destruct (Rlt_dec (7 / 5) (sqrt 2)) as [Hlt|Hge]; [exact Hlt|].
  exfalso. assert (sqrt 2 <= 7 / 5) by lra. nra.
Qed.

Definition g (N v : R) : R :=
  N * sqrt PI * (1 - exp (- (v * v / 4))) - (N - 1) * (sqrt 2 * sqrt PI) * (1 - exp (- (v * v / 2))).

Definition cN (N : R) : R := sqrt PI * ((N - 1) * sqrt 2 - N / 2).

(* exact remainder of the kernel around its quadratic tangent *)
Lemma kernel_identity (N v : R) :
  g N v + cN N / 2 * (v * v)
  = sqrt PI * ((N - 1) * sqrt 2 * ((exp (- (v * v / 4)) - 1) * (exp (- (v * v / 4)) - 1))
               + (2 * sqrt 2 * (N - 1) - N) * h (v * v / 4)).
Proof.
  unfold g, cN, h.
  replace (- (v * v / 2)) with (- (v * v / 4) + - (v * v / 4)) by field.
  rewrite exp_plus. field.
Qed.

Theorem kernel_bound (N v : R) : 2 <= N -> - (cN N / 2) * (v * v) <= g N v.
Proof.
  intros HN. pose proof (kernel_identity N v) as Hid.
  destruct sqrt2_bounds as [Hs _].
  assert (Hp : 0 < sqrt PI) by (apply sqrt_lt_R0; apply PI_RGT_0).
  pose proof (h_nonneg (v * v / 4)) as Hh.
  set (e := exp (- (v * v / 4))) in *.
  assert (H1 : 0 <= (N - 1) * sqrt 2 * ((e - 1) * (e - 1))).
  { apply Rmult_le_pos; [nra|]. pose proof (Rle_0_sqr (e - 1)) as Hq. unfold Rsqr in Hq. exact Hq. }
  assert (H2 : 0 <= (2 * sqrt 2 * (N - 1) - N) * h (v * v / 4)).
  { apply Rmult_le_pos; [nra|exact Hh]. }
  assert (H3 : 0 <= sqrt PI * ((N - 1) * sqrt 2 * ((e - 1) * (e - 1))
                               + (2 * sqrt 2 * (N - 1) - N) * h (v * v / 4))).
  { apply Rmult_le_pos; lra. }
  lra.
Qed.

Lemma cN_pos (N : R) : 2 <= N -> 0 < cN N.
Proof.
  intros HN. unfold cN. destruct sqrt2_bounds as [Hs _].
  assert (Hp : 0 < sqrt PI) by (apply sqrt_lt_R0; apply PI_RGT_0).
  apply Rmult_lt_0_compat; [exact Hp|nra].
Qed.

(* N = 1: T_1(Y) - T_1(0) = E [ 2 sqrt(pi) (1 - exp(-Y^2/4)) ], and the integrand is >= 0,
   with equality only at y = 0 *)
Lemma batch_one_kernel (y : R) :
  0 <= 2 * sqrt PI * (1 - exp (- (y * y / 4))) /\
  (2 * sqrt PI * (1 - exp (- (y * y / 4))) = 0 -> y = 0).
Proof.
  assert (Hp : 0 < sqrt PI) by (apply sqrt_lt_R0; apply PI_RGT_0).
  assert (Hle : exp (- (y * y / 4)) <= 1).
  { rewrite <- exp_0. destruct (Req_dec (y * y / 4) 0) as [H0|H0].
    - rewrite H0, Ropp_0. lra.
    - left. apply exp_increasing. pose proof (Rle_0_sqr y) as Hq. unfold Rsqr in Hq. lra. }
  split.
  - apply Rmult_le_pos; lra.
  - intros H. assert (He : exp (- (y * y / 4)) = 1) by nra.
    rewrite <- exp_0 in He. apply exp_inv in He.
    assert (y * y = 0) by lra. nra.
Qed.

(* Assembly.  EgV = E g_N(V), EV2 = E V^2 = 2 Var(Y), K = 1 - 2 E e^{-Y^2/4} + E e^{-V^2/4} >= 0
   (a Gaussian integral of |1 - psi|^2), and Delta = T_N(Y) - T_N(0) = EgV + N sqrt(pi) K.
   The hypothesis HE is the expectation of kernel_bound. *)
Lemma batch_tangent_assembly (N EgV EV2 K VarY Delta : R) :
  2 <= N ->
  - (cN N / 2) * EV2 <= EgV ->
  EV2 = 2 * VarY ->
  0 <= K ->
  Delta = EgV + N * sqrt PI * K ->
  - cN N * VarY <= Delta.
Proof.
  intros HN HE HV HK HD.
  assert (Hp : 0 < sqrt PI) by (apply sqrt_lt_R0; apply PI_RGT_0).
  assert (0 <= N * sqrt PI * K).
  { apply Rmult_le_pos; [|exact HK]. apply Rmult_le_pos; lra. }
  subst EV2. nra.
Qed.
