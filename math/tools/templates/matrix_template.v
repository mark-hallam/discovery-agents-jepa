(* MAIN: trace_cyclic rank_bottleneck *)
(* Template B: matrices over a field with mathcomp. Do not import Reals in the same file. *)
From mathcomp Require Import all_ssreflect all_algebra.
Set Implicit Arguments. Unset Strict Implicit. Unset Printing Implicit Defensive.
Import GRing.Theory.
Local Open Scope ring_scope.

Lemma trace_cyclic (R : comRingType) n (A B : 'M[R]_n) : \tr (A *m B) = \tr (B *m A).
Proof. exact: mxtrace_mulC. Qed.

(* rank of a product through a k-dimensional bottleneck is at most k *)
Lemma rank_bottleneck (F : fieldType) d k (A : 'M[F]_(d, k)) (B : 'M[F]_(k, d)) :
  (\rank (A *m B) <= k)%N.
Proof. by apply: leq_trans (mxrankM_maxl A B) (rank_leq_col A). Qed.
