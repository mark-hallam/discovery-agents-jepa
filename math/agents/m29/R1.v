(* MAIN: one_minus_cos_le integrand_identity psi_modulus_bound integrand_tangent sigreg_tangent_bound sigreg_collapse_value threshold_equiv collapse_is_global_min *)
(* R1: SIGReg's tangent bound at collapse, and the exact collapse threshold of LeJEPA.

   What is formalised (everything below is for finitely supported laws and a finite
   quadrature measure, where every expectation and every integral is a finite sum):

   - a "law" is a finite list of (probability, atom) pairs, with probabilities >= 0 summing to 1;
   - a "quadrature" is a finite list of nodes (w, t, phi): weight w >= 0 of the measure nu at the
     frequency t, and value phi in [0,1] of the target characteristic function at t.
     (The lab SIGReg code is exactly of this form: 17 trapezoid nodes on [-5,5],
      w = trapezoid weight * exp(-t^2/2), phi = exp(-t^2/2).)
   - S l q = sum over nodes of w * |psi_l(t) - phi|^2, psi_l the characteristic function of l.

   Main theorem sigreg_tangent_bound:
        S(l) >= S(collapse at 0) - c * Var(l),      c = sum_nodes w * t^2 * (1 - phi).
   Then the scalar assembly for the LeJEPA loss (collapse_is_global_min) and the
   closed form of the threshold (threshold_equiv).  *)
From Coq Require Import Reals Lra Psatz List.
Import ListNotations.
Local Open Scope R_scope.

(* ---------- 1. elementary: 1 - cos x <= x^2/2 ---------- *)
Lemma sin_sq_le (y : R) : sin y * sin y <= y * y.
Proof.
  assert (H : forall z, 0 <= z -> sin z * sin z <= z * z).
  { intros z Hz. destruct (Rle_lt_or_eq_dec 0 z Hz) as [Hpos|Heq].
    - pose proof (sin_lt_x z Hpos) as H1.
      pose proof (SIN_bound z) as [H2 H3].
      destruct (Rle_dec 1 z) as [Hz1|Hz1].
      + assert (sin z * sin z <= 1) by nra. nra.
      + assert (Hz2 : z < 1) by lra.
        assert (0 < sin z).
        { apply sin_gt_0; [lra|]. pose proof PI_RGT_0. pose proof (PI2_3_2). 
          assert (3/2 < PI/2) by lra. lra. }
        nra.
    - subst z. rewrite sin_0. lra. }
  destruct (Rle_dec 0 y) as [Hy|Hy].
  - apply H; exact Hy.
  - assert (Hy' : 0 <= - y) by lra. specialize (H (- y) Hy').
    rewrite sin_neg in H. nra.
Qed.

Lemma one_minus_cos_le (x : R) : 1 - cos x <= x * x / 2.
Proof.
  replace x with (2 * (x / 2)) at 1 by field.
  rewrite cos_2a_sin. pose proof (sin_sq_le (x / 2)). nra.
Qed.

(* ---------- 2. finitely supported laws ---------- *)
Definition law := list (R * R).          (* (probability, atom) *)

Fixpoint E (g : R -> R) (l : law) : R :=
  match l with
  | [] => 0
  | (p, y) :: l' => p * g y + E g l'
  end.

Fixpoint nonneg_probs (l : law) : Prop :=
  match l with
  | [] => True
  | (p, _) :: l' => 0 <= p /\ nonneg_probs l'
  end.

Definition is_law (l : law) : Prop := nonneg_probs l /\ E (fun _ => 1) l = 1.

Definition mean (l : law) : R := E (fun y => y) l.
Definition var (l : law) : R := E (fun y => (y - mean l) * (y - mean l)) l.
Definition psi_re (l : law) (t : R) : R := E (fun y => cos (t * y)) l.   (* Re E exp(i t Y) *)
Definition psi_im (l : law) (t : R) : R := E (fun y => sin (t * y)) l.   (* Im E exp(i t Y) *)

Lemma E_mono (g h : R -> R) (l : law) :
  nonneg_probs l -> (forall y, g y <= h y) -> E g l <= E h l.
Proof.
  induction l as [|[p y] l IH]; simpl; intros Hp Hgh; [lra|].
  destruct Hp as [Hp0 Hp]. specialize (IH Hp Hgh). specialize (Hgh y). nra.
Qed.

Lemma E_lin (a b : R) (g h : R -> R) (l : law) :
  E (fun y => a * g y + b * h y) l = a * E g l + b * E h l.
Proof. induction l as [|[p y] l IH]; simpl; [ring|]. rewrite IH. ring. Qed.

Lemma E_ext (g h : R -> R) (l : law) : (forall y, g y = h y) -> E g l = E h l.
Proof. intros Hgh. induction l as [|[p y] l IH]; simpl; [reflexivity|]. rewrite IH, Hgh. reflexivity. Qed.

(* 1 - |psi(t)|^2 <= t^2 Var *)
Lemma psi_modulus_bound (l : law) (t : R) :
  is_law l ->
  1 - (psi_re l t * psi_re l t + psi_im l t * psi_im l t) <= t * t * var l.
Proof.
  intros [Hp Hm]. set (m := mean l).
  set (C := E (fun y => cos (t * (y - m))) l).
  assert (HC : C = cos (t * m) * psi_re l t + sin (t * m) * psi_im l t).
  { unfold C, psi_re, psi_im. rewrite <- E_lin. apply E_ext. intros y.
    replace (t * (y - m)) with (t * y - t * m) by ring. rewrite cos_minus. ring. }
  assert (HClow : 1 - t * t * var l / 2 <= C).
  { unfold C.
    assert (Hlin : 1 - t * t * var l / 2
                   = E (fun y => 1 * 1 + (- (t * t / 2)) * ((y - m) * (y - m))) l).
    { rewrite E_lin. unfold var. fold m. change (E (fun _ : R => 1) l) with (E (fun _ => 1) l).
      rewrite Hm. field. }
    rewrite Hlin. apply E_mono; [exact Hp|]. intros y.
    pose proof (one_minus_cos_le (t * (y - m))). nra. }
  pose proof (sin2_cos2 (t * m)) as Hsc. unfold Rsqr in Hsc.
  set (c := cos (t * m)) in *. set (s := sin (t * m)) in *.
  set (a := psi_re l t) in *. set (b := psi_im l t) in *.
  set (V := var l) in *.
  assert (HCS : C * C <= a * a + b * b).
  { rewrite HC. 
    assert ((c * a + s * b) * (c * a + s * b) + (s * a - c * b) * (s * a - c * b)
            = (s * s + c * c) * (a * a + b * b)) by ring.
    pose proof (Rle_0_sqr (s * a - c * b)) as Hsq. unfold Rsqr in Hsq. nra. }
  destruct (Rle_dec 0 (1 - t * t * V / 2)) as [Hpos|Hneg].
  - assert ((1 - t * t * V / 2) * (1 - t * t * V / 2) <= C * C) by nra.
    pose proof (Rle_0_sqr (t * t * V)) as Hsq. unfold Rsqr in Hsq. nra.
  - pose proof (Rle_0_sqr a) as Ha. pose proof (Rle_0_sqr b) as Hb. unfold Rsqr in Ha, Hb. nra.
Qed.

(* ---------- 3. the integrand ---------- *)
(* exact pointwise identity: with a + i b = psi(t), p = phi(t), q = t^2 Var,
   |psi - phi|^2 - |1 - phi|^2 + (1 - phi) q
       = (1 - phi) (q - (1 - |psi|^2)) + phi |1 - psi|^2                                  *)
Lemma integrand_identity (a b p q : R) :
  ((a - p) * (a - p) + b * b) - (1 - p) * (1 - p) + (1 - p) * q
  = (1 - p) * (q - (1 - (a * a + b * b))) + p * ((1 - a) * (1 - a) + b * b).
Proof. ring. Qed.

Definition integrand (l : law) (t phi : R) : R :=
  (psi_re l t - phi) * (psi_re l t - phi) + psi_im l t * psi_im l t.   (* |psi_l(t) - phi|^2 *)

Lemma integrand_tangent (l : law) (t phi : R) :
  is_law l -> 0 <= phi <= 1 ->
  (1 - phi) * (1 - phi) - (1 - phi) * (t * t) * var l <= integrand l t phi.
Proof.
  intros Hl [Hp0 Hp1]. pose proof (psi_modulus_bound l t Hl) as Hmod.
  unfold integrand. set (a := psi_re l t) in *. set (b := psi_im l t) in *.
  pose proof (integrand_identity a b phi (t * t * var l)) as Hid.
  assert (0 <= (1 - phi) * (t * t * var l - (1 - (a * a + b * b)))) by (apply Rmult_le_pos; lra).
  assert (0 <= phi * ((1 - a) * (1 - a) + b * b)).
  { apply Rmult_le_pos; [lra|]. pose proof (Rle_0_sqr (1 - a)) as H1. pose proof (Rle_0_sqr b) as H2.
    unfold Rsqr in H1, H2. lra. }
  lra.
Qed.

(* ---------- 4. the statistic for a finite quadrature measure ---------- *)
Definition quad := list (R * R * R).     (* nodes (w, t, phi) *)

Fixpoint good_quad (q : quad) : Prop :=
  match q with
  | [] => True
  | (w, _, phi) :: q' => 0 <= w /\ 0 <= phi <= 1 /\ good_quad q'
  end.

Fixpoint S (l : law) (q : quad) : R :=          (* integral |psi_l - phi|^2 d nu *)
  match q with
  | [] => 0
  | (w, t, phi) :: q' => w * integrand l t phi + S l q'
  end.

Fixpoint cconst (q : quad) : R :=               (* c = integral t^2 (1 - phi) d nu *)
  match q with
  | [] => 0
  | (w, t, phi) :: q' => w * (t * t) * (1 - phi) + cconst q'
  end.

Definition collapsed : law := [(1, 0)].         (* the embedding is the constant 0 *)

Lemma sigreg_collapse_value (q : quad) :
  S collapsed q = fold_right (fun n acc => let '(w, t, phi) := n in w * ((1 - phi) * (1 - phi)) + acc) 0 q.
Proof.
  induction q as [|[[w t] phi] q IH]; simpl; [reflexivity|].
  rewrite IH. unfold integrand, psi_re, psi_im, collapsed. simpl.
  rewrite Rmult_0_r, cos_0, sin_0. ring.
Qed.

(* MAIN THEOREM (one direction of the embedding, finite law, finite quadrature):
   S(Y) >= S(0) - c Var(Y). *)
Theorem sigreg_tangent_bound (l : law) (q : quad) :
  is_law l -> good_quad q ->
  S collapsed q - cconst q * var l <= S l q.
Proof.
  intros Hl. induction q as [|[[w t] phi] q IH]; simpl; intros Hq.
  - lra.
  - destruct Hq as [Hw [Hphi Hq]]. specialize (IH Hq).
    pose proof (integrand_tangent l t phi Hl Hphi) as Hint.
    assert (Hc : integrand collapsed t phi = (1 - phi) * (1 - phi)).
    { unfold integrand, psi_re, psi_im, collapsed. simpl. rewrite Rmult_0_r, cos_0, sin_0. ring. }
    rewrite Hc.
    assert (w * ((1 - phi) * (1 - phi) - (1 - phi) * (t * t) * var l) <= w * integrand l t phi)
      by (apply Rmult_le_compat_l; assumption).
    nra.
Qed.

(* ---------- 5. assembly for the LeJEPA loss and the threshold ---------- *)
(* threshold: (1-lam) mu - lam c / d >= 0  <->  lam <= d mu / (c + d mu) *)
Lemma threshold_equiv (lam mu c d : R) :
  0 < c -> 0 < d -> 0 <= mu ->
  (0 <= (1 - lam) * mu - lam * c / d  <->  lam <= d * mu / (c + d * mu)).
Proof.
  intros Hc Hd Hmu.
  assert (Hpos : 0 < c + d * mu) by nra.
  assert (Heq : (1 - lam) * mu - lam * c / d = (c + d * mu) / d * (d * mu / (c + d * mu) - lam)).
  { field. split; lra. }
  rewrite Heq.
  assert (Hk : 0 < (c + d * mu) / d) by (apply Rdiv_lt_0_compat; assumption).
  split; intros H.
  - assert (0 <= d * mu / (c + d * mu) - lam) by nra. lra.
  - apply Rmult_le_pos; lra.
Qed.

(* If the prediction loss dominates mu * V (V = trace of the embedding covariance), SIGReg obeys
   the tangent bound with slope c/d, and lam is below the threshold, then the total loss of
   any encoder is at least the loss lam * S0 of the collapsed encoder. *)
Lemma collapse_is_global_min (lam mu c d V Lpred Sig S0 : R) :
  0 <= lam <= 1 -> 0 < c -> 0 < d -> 0 <= mu -> 0 <= V ->
  mu * V <= Lpred ->
  S0 - c / d * V <= Sig ->
  lam <= d * mu / (c + d * mu) ->
  lam * S0 <= (1 - lam) * Lpred + lam * Sig.
Proof.
  intros [Hl0 Hl1] Hc Hd Hmu HV HL HS Hlam.
  apply (threshold_equiv lam mu c d Hc Hd Hmu) in Hlam.
  assert (H1 : (1 - lam) * (mu * V) <= (1 - lam) * Lpred) by (apply Rmult_le_compat_l; lra).
  assert (H2 : lam * (S0 - c / d * V) <= lam * Sig) by (apply Rmult_le_compat_l; lra).
  assert (H3 : 0 <= ((1 - lam) * mu - lam * c / d) * V) by (apply Rmult_le_pos; lra).
  unfold Rdiv in *. nra.
Qed.
