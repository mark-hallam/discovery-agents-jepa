(* MAIN: sq_mean_ineq exp_bound deriv_example *)
(* Template A: real analysis with the Coq standard library Reals, Coquelicot and Interval. *)
From Coq Require Import Reals Lra Psatz.
From Coquelicot Require Import Coquelicot.
From Interval Require Import Tactic.
Local Open Scope R_scope.

Lemma sq_mean_ineq (x y : R) : 2 * x * y <= x * x + y * y.
Proof. psatz R 2. Qed.  (* nra alone fails here; psatz (uses csdp, installed) or a hint like (Rle_0_sqr (x-y)) works *)

Lemma exp_bound (x : R) : 0 <= x <= 1 -> exp x <= 3.
Proof. intros H. interval. Qed.

Lemma deriv_example (x : R) : is_derive (fun t => t * t + exp t) x (2 * x + exp x).
Proof. auto_derive; [exact I | ring]. Qed.
