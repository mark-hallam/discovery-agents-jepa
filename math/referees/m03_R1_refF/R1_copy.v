(* MAIN: path_cert delay_upper delay_lower delay_loss_bound delay_min_attained erase_loss_bound erase_strictly_worse *)
(* Deterministic core of R1: one-dimensional whitened linear JEPA on the n-tap delay line.
   Coordinates are indexed 1..n with n = S m.  For an encoder w (a function nat -> R, only
   w 1 .. w n matter), sq w n = sum_{i=1..n} w_i^2 and cr w (n-1) = sum_{i=1..n-1} w_i w_{i+1}
   (= w^T J w, J the n x n shift).  The population loss of encoder w and scalar predictor p is
   1 - 2 p (w^T J w) + p^2 when sq w n = 1 (this evaluation of the expectation is in R1.md). *)
From Coq Require Import Reals Lra Psatz Lia.
Local Open Scope R_scope.

Fixpoint sq (w : nat -> R) (m : nat) : R :=
  match m with O => 0 | S k => sq w k + w (S k) * w (S k) end.

Fixpoint cr (w : nat -> R) (m : nat) : R :=
  match m with O => 0 | S k => cr w k + w (S k) * w (S (S k)) end.

(* Abstract positive-eigenvector certificate. *)
Lemma path_cert (s w : nat -> R) (c e : R) (m : nat) :
  e * e = 1 ->
  s O = 0 ->
  (forall i, (1 <= i <= S m)%nat -> 0 < s i) ->
  (forall i, (1 <= i <= S m)%nat -> s (S i) + s (pred i) = c * s i) ->
  forall k, (k <= m)%nat ->
  0 <= c * sq w (S k) - 2 * e * cr w k - (s (S (S k)) / s (S k)) * (w (S k) * w (S k)).
Proof.
  intros He H0 Hpos Hrec k. induction k as [|k IH]; intros Hk.
  - simpl. assert (H1 := Hrec 1%nat ltac:(lia)). simpl in H1. rewrite H0 in H1.
    assert (Hp := Hpos 1%nat ltac:(lia)).
    assert (Hc : s 2%nat / s 1%nat = c) by (rewrite Rplus_0_r in H1; rewrite H1; field; lra).
    rewrite Hc. lra.
  - assert (IH' := IH ltac:(lia)). clear IH.
    assert (Ha := Hpos (S k) ltac:(lia)).
    assert (Hb := Hpos (S (S k)) ltac:(lia)).
    assert (Hr := Hrec (S (S k)) ltac:(lia)). simpl pred in Hr.
    set (a := s (S k)) in *. set (b := s (S (S k))) in *. set (d3 := s (S (S (S k)))) in *.
    assert (Hc : c = (d3 + a) / b) by (rewrite Hr; field; lra).
    set (x := w (S k)) in *. set (y := w (S (S k))) in *.
    change (sq w (S (S k))) with (sq w (S k) + y * y).
    change (cr w (S k)) with (cr w k + x * y).
    fold d3.
    assert (Hid : c * (sq w (S k) + y * y) - 2 * e * (cr w k + x * y) - d3 / b * (y * y)
             = (c * sq w (S k) - 2 * e * cr w k - b / a * (x * x))
               + (b / a) * ((x - e * (a / b) * y) * (x - e * (a / b) * y))
               + (1 - e * e) * (a / b) * (y * y)).
    { rewrite Hc. field. split; lra. }
    rewrite Hid, He.
    assert (Hba : 0 < b / a) by (apply Rdiv_lt_0_compat; lra).
    assert (Hsq := Rle_0_sqr (x - e * (a / b) * y)). unfold Rsqr in Hsq.
    assert (0 <= b / a * ((x - e * (a / b) * y) * (x - e * (a / b) * y))) by (apply Rmult_le_pos; lra).
    lra.
Qed.

Definition th (m : nat) : R := PI / INR (S (S m)).
Definition sn (m : nat) (i : nat) : R := sin (INR i * th m).

Lemma INRpos (m : nat) : 0 < INR (S m).
Proof. apply lt_0_INR; lia. Qed.

Lemma sn0 m : sn m O = 0.
Proof. unfold sn. simpl. rewrite Rmult_0_l. apply sin_0. Qed.

Lemma sn_pos m i : (1 <= i <= S m)%nat -> 0 < sn m i.
Proof.
  intros Hi. unfold sn, th. assert (HN := INRpos (S m)).
  assert (Hi1 : 0 < INR i) by (apply lt_0_INR; lia).
  assert (Hi2 : INR i < INR (S (S m))) by (apply lt_INR; lia).
  assert (HPI := PI_RGT_0).
  apply sin_gt_0.
  - apply Rmult_lt_0_compat; [lra|]. apply Rdiv_lt_0_compat; lra.
  - replace (INR i * (PI / INR (S (S m)))) with (PI * (INR i / INR (S (S m)))) by (field; lra).
    rewrite <- (Rmult_1_r PI) at 2. apply Rmult_lt_compat_l; [lra|].
    apply (Rmult_lt_reg_r (INR (S (S m)))); [lra|]. unfold Rdiv. rewrite Rmult_assoc, Rinv_l; lra.
Qed.

Lemma sn_rec m i : (1 <= i)%nat -> sn m (S i) + sn m (pred i) = 2 * cos (th m) * sn m i.
Proof.
  intros Hi. unfold sn. destruct i as [|j]; [lia|]. simpl pred.
  replace (INR (S (S j)) * th m) with (INR (S j) * th m + th m) by (rewrite (S_INR (S j)); ring).
  replace (INR j * th m) with (INR (S j) * th m - th m) by (rewrite (S_INR j); ring).
  rewrite sin_plus, sin_minus. ring.
Qed.

Lemma sn_end m : sn m (S (S m)) = 0.
Proof.
  unfold sn, th. assert (HN := INRpos (S m)).
  replace (INR (S (S m)) * (PI / INR (S (S m)))) with PI by (field; lra). apply sin_PI.
Qed.

Lemma delay_signed (w : nat -> R) (m : nat) (e : R) : e * e = 1 ->
  2 * e * cr w m <= 2 * cos (th m) * sq w (S m).
Proof.
  intros He.
  assert (H := path_cert (sn m) w (2 * cos (th m)) e m He (sn0 m) (sn_pos m)
                 (fun i Hi => sn_rec m i (proj1 Hi)) m (le_n m)).
  rewrite sn_end in H. unfold Rdiv in H. rewrite Rmult_0_l, Rmult_0_l in H. lra.
Qed.

(* w^T J w <= cos(pi/(n+1)) |w|^2, n = S m *)
Theorem delay_upper (w : nat -> R) (m : nat) : cr w m <= cos (th m) * sq w (S m).
Proof. assert (H := delay_signed w m 1 ltac:(lra)). lra. Qed.

Theorem delay_lower (w : nat -> R) (m : nat) : - (cos (th m) * sq w (S m)) <= cr w m.
Proof. assert (H := delay_signed w m (-1) ltac:(lra)). lra. Qed.

(* Loss lower bound: every unit encoder and every predictor p has loss >= sin^2(pi/(n+1)). *)
Theorem delay_loss_bound (w : nat -> R) (m : nat) (p : R) :
  sq w (S m) = 1 -> sin (th m) * sin (th m) <= 1 - 2 * p * cr w m + p * p.
Proof.
  intros Hn. assert (Hu := delay_upper w m). assert (Hl := delay_lower w m).
  rewrite Hn in Hu, Hl. rewrite Rmult_1_r in Hu, Hl.
  assert (Hsc := sin2_cos2 (th m)). unfold Rsqr in Hsc.
  set (q := cr w m) in *. set (c := cos (th m)) in *.
  assert (Hq : q * q <= c * c) by nra.
  assert (Hp : 0 <= (p - q) * (p - q)) by apply Rle_0_sqr.
  nra.
Qed.

(* equality case of the certificate for the sine vector itself *)
Lemma sn_eq_aux (s : nat -> R) (c : R) (m : nat) :
  s O = 0 ->
  (forall i, (1 <= i <= S m)%nat -> s (S i) + s (pred i) = c * s i) ->
  forall k, (k <= m)%nat -> c * sq s (S k) = 2 * cr s k + s (S k) * s (S (S k)).
Proof.
  intros H0 Hrec k. induction k as [|k IH]; intros Hk.
  - simpl. assert (H1 := Hrec 1%nat ltac:(lia)). simpl in H1. rewrite H0 in H1. nra.
  - assert (IH' := IH ltac:(lia)). clear IH.
    assert (Hr := Hrec (S (S k)) ltac:(lia)). simpl pred in Hr.
    change (sq s (S (S k))) with (sq s (S k) + s (S (S k)) * s (S (S k))).
    change (cr s (S k)) with (cr s k + s (S k) * s (S (S k))).
    nra.
Qed.

Lemma sq_scale (s : nat -> R) (r : R) (k : nat) : sq (fun i => s i * r) k = sq s k * (r * r).
Proof. induction k as [|k IH]; simpl; [ring | rewrite IH; ring]. Qed.

Lemma cr_scale (s : nat -> R) (r : R) (k : nat) : cr (fun i => s i * r) k = cr s k * (r * r).
Proof. induction k as [|k IH]; simpl; [ring | rewrite IH; ring]. Qed.

Lemma sq_sn_pos m : 0 < sq (sn m) (S m).
Proof.
  assert (Hge : forall k, 0 <= sq (sn m) k).
  { induction k as [|k IH]; simpl; [lra|]. assert (H := Rle_0_sqr (sn m (S k))). unfold Rsqr in H. lra. }
  simpl. assert (H := Hge m). assert (Hp := sn_pos m (S m) ltac:(lia)).
  assert (0 < sn m (S m) * sn m (S m)) by (apply Rmult_lt_0_compat; lra). lra.
Qed.

(* The bound is attained: a unit encoder (the normalised half-sine window) and p = cos(pi/(n+1)). *)
Theorem delay_min_attained (m : nat) :
  exists (w : nat -> R) (p : R),
    sq w (S m) = 1 /\ (forall i, (1 <= i <= S m)%nat -> 0 < w i) /\
    1 - 2 * p * cr w m + p * p = sin (th m) * sin (th m).
Proof.
  set (N := sq (sn m) (S m)). assert (HN : 0 < N) by apply sq_sn_pos.
  set (r := / sqrt N).
  assert (Hs : 0 < sqrt N) by (apply sqrt_lt_R0; exact HN).
  assert (Hrr : r * r = / N).
  { unfold r. rewrite <- Rinv_mult. rewrite sqrt_sqrt; lra. }
  assert (Hr : 0 < r) by (unfold r; apply Rinv_0_lt_compat; exact Hs).
  exists (fun i => sn m i * r), (cos (th m)).
  rewrite sq_scale, cr_scale, Hrr. fold N.
  assert (Heq := sn_eq_aux (sn m) (2 * cos (th m)) m (sn0 m)
                   (fun i Hi => sn_rec m i (proj1 Hi)) m (le_n m)).
  rewrite sn_end in Heq. fold N in Heq.
  assert (Hcr : cr (sn m) m = cos (th m) * N) by lra.
  split; [field; lra|]. split.
  - intros i Hi. apply Rmult_lt_0_compat; [apply sn_pos; exact Hi | exact Hr].
  - rewrite Hcr. assert (Hsc := sin2_cos2 (th m)). unfold Rsqr in Hsc.
    replace (cos (th m) * N * / N) with (cos (th m)) by (field; lra). lra.
Qed.

(* Erasing the unpredictable coordinate n = m+2 (w_n = 0) costs: loss >= sin^2(pi/n). *)
Theorem erase_loss_bound (w : nat -> R) (m : nat) (p : R) :
  w (S (S m)) = 0 -> sq w (S (S m)) = 1 ->
  sin (th m) * sin (th m) <= 1 - 2 * p * cr w (S m) + p * p.
Proof.
  intros Hz Hn.
  change (sq w (S (S m))) with (sq w (S m) + w (S (S m)) * w (S (S m))) in Hn.
  change (cr w (S m)) with (cr w m + w (S m) * w (S (S m))).
  rewrite Hz in *. rewrite Rmult_0_r, Rplus_0_r in *.
  apply delay_loss_bound. exact Hn.
Qed.

(* sin^2(pi/(n+1)) < sin^2(pi/n) for n = m+2 >= 2 *)
Theorem erase_strictly_worse (m : nat) :
  sin (th (S m)) * sin (th (S m)) < sin (th m) * sin (th m).
Proof.
  unfold th. assert (HPI := PI_RGT_0).
  assert (H2 : 2 <= INR (S (S m))).
  { replace 2 with (INR 2) by (simpl; lra). apply le_INR; lia. }
  assert (H3 : INR (S (S (S m))) = INR (S (S m)) + 1) by apply S_INR.
  set (a := INR (S (S m))) in *. rewrite H3.
  assert (Hlt : PI / (a + 1) < PI / a).
  { unfold Rdiv. apply Rmult_lt_compat_l; [lra|]. apply Rinv_lt_contravar; [nra|lra]. }
  assert (Hpos : 0 < PI / (a + 1)) by (apply Rdiv_lt_0_compat; lra).
  assert (Hle : PI / a <= PI / 2).
  { unfold Rdiv. apply Rmult_le_compat_l; [lra|]. apply Rinv_le_contravar; lra. }
  assert (Hs1 : 0 < sin (PI / (a + 1))) by (apply sin_gt_0; lra).
  assert (Hs2 : sin (PI / (a + 1)) < sin (PI / a)) by (apply sin_increasing_1; lra).
  nra.
Qed.
