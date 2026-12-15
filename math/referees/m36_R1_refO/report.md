# Referee report: m36/R1 (refO)

**Tested.** attack.py was written from the statement alone and ran 273 checks with 0 failures (attack_output.txt).
- (B): S(u), integrated directly from the mixture characteristic function (d up to 10, condition numbers up to 1e6), matches F(a<u,m>) to 3e-14.
- (C): no (w,b) beats Phi_N(a/sqrt(1-a^2)).
- (A): the two whitened variables differ by an orthogonal map.
- G_d: the sphere average matches quadrature.
- (D): F(1) = 0.1093573761, F'(s)/s^7 >= 0.1042 on (0,1], and G_d is increasing. 200 same-d pairs were ordered consistently.
- (E): F = C s^8 + O(s^10) with the stated C, and d^4 G_d/a^8 goes to 1.367919 (d up to 1e5).

**Proof.** I checked Steps 1 to 13 and found no failing step:
- The orthogonal Q, the Gaussian integrals and the substitution sigma = s/sqrt(3) are correct.
- The Step 8 domination holds, since 1/(2 s1^2) > 1.
- (9a) to (9c) hold. The Step 10 bracket is 7.88e-3 - 1.7e-8 > 0.
- The Bayes and Sherman-Morrison steps and the Step 12-13 limits are sound.

Minor gaps: (A) leaves finite second moments implicit, and Step 4's term-by-term integration is routine.

**Coq** (recompiled: PASS, standard axioms). It proves only real-variable lemmas:
- x cos x - sin x <= 0, and Phi = h^2 is nondecreasing on [0,pi].
- The pointwise bounds (9a) to (9c), the tail antiderivative and the final Step 10 inequality.
- F(0) = 0.
- F is strictly increasing for s in [0.1414, 1]. Its Fcl equals the stated F.

It does not check integrals, sphere averages, (A), (B), (C), (E), or monotonicity on (0, 0.1414). The FORMALISED section says exactly this, so the file is faithful and covers the core of (D).

**Objections** (objections.py).
- O1, confirmed: the reversal does not hold across dimensions. d=1, a=0.5 gives acc 0.718 and W 7.8e-5. d=20, a=0.95 gives acc 0.999 and W 5.6e-6. The statement restricts to the same d, so this is a scope note only.
- O2, refuted: a doubt about the tightness of the Step 10 constants.
- O3, refuted: a doubt about F' on the range Coq does not cover. At 80 digits, min F'/s^7 = 0.10422 > 0.

**Verdict: PASS.** No counterexample, a correct proof with routine gaps, and a faithful Coq file for the deterministic core of (D).
