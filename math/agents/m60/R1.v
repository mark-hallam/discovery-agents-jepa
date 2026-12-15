(* MAIN: slice_min slice_min_unique collapse_regime collapse_unique pure_sigreg_min pure_sigreg_value *)
(* R1: exact solution of population LeJEPA for a one-bit world (d = 1, identity predictor).
   This file formalises the deterministic core on the zero-bias slice m = 0, after the
   Gaussian integrals have been evaluated (closed form Sig below).  The reduction of a
   general bias m to m = 0 (Lemmas A, B of the written proof) is NOT formalised here. *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

(* SIGReg_pop / sqrt(2 pi) of the two-atom law  (1/2) delta_{m+h} + (1/2) delta_{m-h}. *)
Definition Sig (m h : R) : R :=
  1/2 + / sqrt 3 + exp (-2 * (h * h)) / 2
  - (exp (- ((m + h) * (m + h)) / 4) + exp (- ((m - h) * (m - h)) / 4)) / sqrt 2.

(* LeJEPA loss divided by lambda * sqrt(2 pi); g = 4 p (1 - lambda) / (lambda sqrt(2 pi)). *)
Definition J (g m h : R) : R := g * (h * h) + Sig m h.

Lemma poly8 (x y : R) : 0 <= x -> 0 <= y ->
  x^8 - 8 * x * y^7 + 7 * y^8 =
  (x - y)^2 * (x^6 + 2*x^5*y + 3*x^4*y^2 + 4*x^3*y^3 + 5*x^2*y^4 + 6*x*y^5 + 7*y^6).
Proof. intros; ring. Qed.

Lemma poly8_nonneg (x y : R) : 0 <= x -> 0 <= y -> 0 <= x^8 - 8 * x * y^7 + 7 * y^8.
Proof.
  intros Hx Hy. rewrite poly8 by assumption.
  apply Rmult_le_pos; [apply pow2_ge_0|].
  assert (H1 := pow_le x 6 Hx). assert (H2 := pow_le x 5 Hx). assert (H3 := pow_le x 4 Hx).
  assert (H4 := pow_le x 3 Hx). assert (H5 := pow_le x 2 Hx).
  assert (K1 := pow_le y 6 Hy). assert (K2 := pow_le y 5 Hy). assert (K3 := pow_le y 4 Hy).
  assert (K4 := pow_le y 3 Hy). assert (K5 := pow_le y 2 Hy).
  assert (0 <= x^5*y) by (apply Rmult_le_pos; assumption).
  assert (0 <= x^4*y^2) by (apply Rmult_le_pos; assumption).
  assert (0 <= x^3*y^3) by (apply Rmult_le_pos; assumption).
  assert (0 <= x^2*y^4) by (apply Rmult_le_pos; assumption).
  assert (0 <= x*y^5) by (apply Rmult_le_pos; assumption).
  lra.
Qed.

Lemma poly8_pos (x y : R) : 0 <= x -> 0 < y -> x <> y -> 0 < x^8 - 8 * x * y^7 + 7 * y^8.
Proof.
  intros Hx Hy Hne. rewrite poly8 by lra.
  apply Rmult_lt_0_compat.
  - assert (x - y <> 0) by lra. nra.
  - assert (Hy' : 0 <= y) by lra.
    assert (H1 := pow_le x 6 Hx). assert (H2 := pow_le x 5 Hx). assert (H3 := pow_le x 4 Hx).
    assert (H4 := pow_le x 3 Hx). assert (H5 := pow_le x 2 Hx).
    assert (K1 := pow_lt y 6 Hy). assert (K2 := pow_le y 5 Hy'). assert (K3 := pow_le y 4 Hy').
    assert (K4 := pow_le y 3 Hy'). assert (K5 := pow_le y 2 Hy').
    assert (0 <= x^5*y) by (apply Rmult_le_pos; assumption).
    assert (0 <= x^4*y^2) by (apply Rmult_le_pos; assumption).
    assert (0 <= x^3*y^3) by (apply Rmult_le_pos; assumption).
    assert (0 <= x^2*y^4) by (apply Rmult_le_pos; assumption).
    assert (0 <= x*y^5) by (apply Rmult_le_pos; assumption).
    lra.
Qed.

Lemma exp8 (a : R) : exp a ^ 8 = exp (8 * a).
Proof.
  replace (8 * a) with (a + (a + (a + (a + (a + (a + (a + a))))))) by ring.
  rewrite !exp_plus. ring.
Qed.

Lemma Sig0 (h : R) :
  Sig 0 h = 1/2 + / sqrt 3 + (exp (- (h * h) / 4))^8 / 2 - sqrt 2 * exp (- (h * h) / 4).
Proof.
  unfold Sig.
  replace (- ((0 + h) * (0 + h)) / 4) with (- (h * h) / 4) by field.
  replace (- ((0 - h) * (0 - h)) / 4) with (- (h * h) / 4) by field.
  replace (-2 * (h * h)) with (8 * (- (h * h) / 4)) by field.
  rewrite <- exp8.
  assert (Hs : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  assert (Hp : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (Hi : / sqrt 2 = sqrt 2 * / 2).
  { apply Rmult_eq_reg_l with (sqrt 2); [|lra]. rewrite Rinv_r by lra. lra. }
  unfold Rdiv. rewrite Hi. field. apply Rgt_not_eq, sqrt_lt_R0; lra.
Qed.

(* key one-variable inequality in x = exp(-h^2/4), y = exp(-h0^2/4), L >= h0^2/4 - h^2/4 ... *)
Lemma core (g x y d : R) :
  0 < x -> 0 < y -> 0 <= g -> g = y^8 - sqrt 2 / 4 * y ->
  1 + d <= x / y ->
  (x^8 - 8 * x * y^7 + 7 * y^8) / 2 <=
  (-4 * g * d + x^8 / 2 - sqrt 2 * x) - (y^8 / 2 - sqrt 2 * y).
Proof.
  intros Hx Hy Hg Eg Hd.
  assert (Hgd : g * d <= g * (x / y - 1)) by (apply Rmult_le_compat_l; lra).
  assert (Egy : g * (x / y - 1) = (y^7 - sqrt 2 / 4) * (x - y)).
  { rewrite Eg. field. lra. }
  rewrite Egy in Hgd. nra.
Qed.

(* (iii) non-collapsed regime on the slice m = 0: if h0 solves the stationarity equation
   g = exp(-2 h0^2) - (sqrt 2 / 4) exp(-h0^2/4) with g >= 0, then h0 is a global minimiser. *)
Theorem slice_min (g h0 h : R) :
  0 <= g ->
  g = exp (-2 * (h0 * h0)) - sqrt 2 / 4 * exp (- (h0 * h0) / 4) ->
  J g 0 h0 <= J g 0 h.
Proof.
  intros Hg Eg. unfold J. rewrite !Sig0.
  set (x := exp (- (h * h) / 4)). set (y := exp (- (h0 * h0) / 4)).
  assert (Hx : 0 < x) by apply exp_pos. assert (Hy : 0 < y) by apply exp_pos.
  assert (Eg' : g = y^8 - sqrt 2 / 4 * y).
  { rewrite Eg. unfold y. rewrite exp8. f_equal. f_equal. field. }
  set (d := (h0 * h0) / 4 - (h * h) / 4).
  assert (Hd : 1 + d <= x / y).
  { unfold x, y, Rdiv. rewrite <- exp_Ropp, <- exp_plus.
    replace (- (h * h) * / 4 + - (- (h0 * h0) * / 4)) with d by (unfold d; field).
    apply exp_ineq1_le. }
  assert (Hc := core g x y d Hx Hy Hg Eg' Hd).
  assert (Hp := poly8_nonneg x y (Rlt_le _ _ Hx) (Rlt_le _ _ Hy)).
  unfold d in Hc. lra.
Qed.

(* uniqueness on the slice: any other minimiser has the same h^2 *)
Theorem slice_min_unique (g h0 h : R) :
  0 <= g ->
  g = exp (-2 * (h0 * h0)) - sqrt 2 / 4 * exp (- (h0 * h0) / 4) ->
  h * h <> h0 * h0 ->
  J g 0 h0 < J g 0 h.
Proof.
  intros Hg Eg Hne. unfold J. rewrite !Sig0.
  set (x := exp (- (h * h) / 4)). set (y := exp (- (h0 * h0) / 4)).
  assert (Hx : 0 < x) by apply exp_pos. assert (Hy : 0 < y) by apply exp_pos.
  assert (Eg' : g = y^8 - sqrt 2 / 4 * y).
  { rewrite Eg. unfold y. rewrite exp8. f_equal. f_equal. field. }
  set (d := (h0 * h0) / 4 - (h * h) / 4).
  assert (Hd : 1 + d <= x / y).
  { unfold x, y, Rdiv. rewrite <- exp_Ropp, <- exp_plus.
    replace (- (h * h) * / 4 + - (- (h0 * h0) * / 4)) with d by (unfold d; field).
    apply exp_ineq1_le. }
  assert (Hc := core g x y d Hx Hy Hg Eg' Hd).
  assert (Hxy : x <> y).
  { unfold x, y. intro E. apply exp_inv in E. lra. }
  assert (Hp := poly8_pos x y (Rlt_le _ _ Hx) Hy Hxy).
  unfold d in Hc. lra.
Qed.

(* (ii) collapse regime on the slice m = 0: g >= 1 - sqrt 2 / 4 makes h = 0 the minimiser *)
Theorem collapse_regime (g h : R) :
  1 - sqrt 2 / 4 <= g -> J g 0 0 <= J g 0 h.
Proof.
  intros Hg. unfold J. rewrite !Sig0.
  replace (- (0 * 0) / 4) with 0 by field. rewrite exp_0.
  set (x := exp (- (h * h) / 4)).
  assert (Hx : 0 < x) by apply exp_pos.
  assert (Hd : 1 + (h * h) / 4 <= / x).
  { unfold x. rewrite <- exp_Ropp. replace (- (- (h * h) / 4)) with (h * h / 4) by field.
    apply exp_ineq1_le. }
  assert (Hix : / x * x = 1) by (field; lra).
  assert (Hm : (1 + h * h / 4) * x <= / x * x) by (apply Rmult_le_compat_r; lra).
  assert (Hh : 0 <= h * h) by nra.
  assert (Hhx : 0 <= h * h / 4 * x) by (apply Rmult_le_pos; lra).
  assert (Hx1 : x <= 1) by nra.
  assert (Hq : 1 - x <= h * h / 4).
  { assert (Hd2 := exp_ineq1_le (- (h * h) / 4)). fold x in Hd2. lra. }
  assert (Hs : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  assert (Hsp : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (Hs2 : sqrt 2 < 2) by nra.
  assert (Hgq : (1 - sqrt 2 / 4) * (4 * (1 - x)) <= g * (h * h)).
  { apply Rmult_le_compat; lra. }
  assert (Hp := poly8_nonneg x 1 (Rlt_le _ _ Hx) Rle_0_1).
  nra.
Qed.

Theorem collapse_unique (g h : R) :
  1 - sqrt 2 / 4 <= g -> h <> 0 -> J g 0 0 < J g 0 h.
Proof.
  intros Hg Hne. unfold J. rewrite !Sig0.
  replace (- (0 * 0) / 4) with 0 by field. rewrite exp_0.
  set (x := exp (- (h * h) / 4)).
  assert (Hx : 0 < x) by apply exp_pos.
  assert (Hx1 : x < 1).
  { unfold x. rewrite <- exp_0. apply exp_increasing. nra. }
  assert (Hd : 1 + (h * h) / 4 <= / x).
  { unfold x. rewrite <- exp_Ropp. replace (- (- (h * h) / 4)) with (h * h / 4) by field.
    apply exp_ineq1_le. }
  assert (Hix : / x * x = 1) by (field; lra).
  assert (Hm : (1 + h * h / 4) * x <= / x * x) by (apply Rmult_le_compat_r; lra).
  assert (Hh : 0 <= h * h) by nra.
  assert (Hq : 1 - x <= h * h / 4).
  { assert (Hd2 := exp_ineq1_le (- (h * h) / 4)). fold x in Hd2. lra. }
  assert (Hs : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  assert (Hsp : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (Hs2 : sqrt 2 < 2) by nra.
  assert (Hgq : (1 - sqrt 2 / 4) * (4 * (1 - x)) <= g * (h * h)).
  { apply Rmult_le_compat; lra. }
  assert (Hne1 : x <> 1) by lra.
  assert (Hp := poly8_pos x 1 (Rlt_le _ _ Hx) Rlt_0_1 Hne1).
  nra.
Qed.

(* pure SIGReg (g = 0): the optimal half-gap is h*^2 = (6/7) ln 2 *)
Lemma sqrt2_exp : sqrt 2 = exp (ln 2 / 2).
Proof.
  apply sqrt_lem_1; [lra | left; apply exp_pos |].
  rewrite <- exp_plus. replace (ln 2 / 2 + ln 2 / 2) with (ln 2) by field.
  apply exp_ln; lra.
Qed.

Lemma ln2_pos : 0 < ln 2.
Proof. interval. Qed.

Lemma hstar_sq : sqrt (6/7 * ln 2) * sqrt (6/7 * ln 2) = 6/7 * ln 2.
Proof. apply sqrt_sqrt. pose proof ln2_pos. lra. Qed.

Lemma stationarity_star :
  0 = exp (-2 * (6/7 * ln 2)) - sqrt 2 / 4 * exp (- (6/7 * ln 2) / 4).
Proof.
  rewrite sqrt2_exp.
  assert (H4 : / 4 = exp (- (2 * ln 2))).
  { rewrite exp_Ropp. replace (2 * ln 2) with (ln 2 + ln 2) by ring.
    rewrite exp_plus, exp_ln by lra. field. }
  replace (exp (ln 2 / 2) / 4) with (exp (ln 2 / 2) * exp (- (2 * ln 2)))
    by (rewrite <- H4; reflexivity).
  rewrite <- !exp_plus.
  replace (ln 2 / 2 + - (2 * ln 2) + - (6 / 7 * ln 2) / 4) with (-2 * (6 / 7 * ln 2)) by field.
  ring.
Qed.

Theorem pure_sigreg_min (h : R) : Sig 0 (sqrt (6/7 * ln 2)) <= Sig 0 h.
Proof.
  assert (H := slice_min 0 (sqrt (6/7 * ln 2)) h (Rle_refl 0)).
  unfold J in H. rewrite hstar_sq in H.
  specialize (H stationarity_star). lra.
Qed.

(* minimal value: SIGReg_pop,min / sqrt(2 pi) = 1/2 + 1/sqrt 3 - (7/8) 2^(2/7) *)
Theorem pure_sigreg_value :
  Sig 0 (sqrt (6/7 * ln 2)) = 1/2 + / sqrt 3 - 7/8 * exp (2/7 * ln 2).
Proof.
  unfold Sig.
  replace (- ((0 + sqrt (6/7 * ln 2)) * (0 + sqrt (6/7 * ln 2))) / 4)
    with (- (sqrt (6/7 * ln 2) * sqrt (6/7 * ln 2)) / 4) by field.
  replace (- ((0 - sqrt (6/7 * ln 2)) * (0 - sqrt (6/7 * ln 2))) / 4)
    with (- (sqrt (6/7 * ln 2) * sqrt (6/7 * ln 2)) / 4) by field.
  rewrite hstar_sq.
  assert (Hs : sqrt 2 * sqrt 2 = 2) by (apply sqrt_sqrt; lra).
  assert (Hsp : 0 < sqrt 2) by (apply sqrt_lt_R0; lra).
  assert (E1 : exp (-2 * (6/7 * ln 2)) = / 4 * exp (2/7 * ln 2)).
  { assert (H4 : / 4 = exp (- (2 * ln 2))).
    { rewrite exp_Ropp. replace (2 * ln 2) with (ln 2 + ln 2) by ring.
      rewrite exp_plus, exp_ln by lra. field. }
    rewrite H4, <- exp_plus. f_equal. field. }
  assert (E2 : exp (- (6/7 * ln 2) / 4) = exp (2/7 * ln 2) / sqrt 2).
  { rewrite sqrt2_exp.
    replace (exp (2/7 * ln 2) / exp (ln 2 / 2)) with (exp (2/7 * ln 2) * / exp (ln 2 / 2))
      by reflexivity.
    rewrite <- exp_Ropp, <- exp_plus. f_equal. field. }
  rewrite E1, E2.
  assert (E3 : (exp (2/7 * ln 2) / sqrt 2 + exp (2/7 * ln 2) / sqrt 2) / sqrt 2
               = exp (2/7 * ln 2)).
  { transitivity (exp (2/7 * ln 2) * 2 / (sqrt 2 * sqrt 2)); [field; lra | rewrite Hs; field]. }
  rewrite E3. field. apply Rgt_not_eq, sqrt_lt_R0; lra.
Qed.
