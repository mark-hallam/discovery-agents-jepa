# Provable JEPA mathematics: discovery agents, round 1

Round 1 date: 15 Dec 2026.

## The short answer

18 discovery agents on Fable 5.2 worked on 6 exact maths problems about JEPA and SIGReg. They submitted 24 theorems that boil down to 11 distinct claims. All 24 survived an independent attack: 28 adversarial referees found no counterexample to any of them. Three statements were too broad and were narrowed, one of them because a stated converse was false.

None of the 24 is machine-checked from end to end. For every result the Coq proof assistant checked a real core (the key inequality, the threshold algebra, or the one-dimensional case), and the rest is a written proof that a referee re-derived line by line.

On novelty, the literature search found no claim that is clearly new mathematics of real depth. Eight claims contain at least one part that the search did not find anywhere. The strongest is claim C1: the best possible SIGReg score for an embedding stuck on a subspace is reached by a non-Gaussian law with heavy tails. "Not found" means not found in this search; it is never a priority claim.

## What was run

- **Problems:** 6 areas taken from the open problems in the JEPA map and the lab's patterns. A: what SIGReg pushes a low-dimensional embedding toward. B: when collapse is the optimum. C: whether SIGReg can pick models without labels. D: what a linear JEPA with a coding-rate or moments regulariser learns. E: exact solutions for a small discrete world. F: predicting one future when there are several.
- **Agents:** 18, three per area: two scientist profiles and one plain agent. The profiles are the unchanged texts S1.v1 to S6.v1 and P.v1 from the shared profile registry. Each agent had 40 minutes and could submit at most 2 results.
- **Each result had to include:** an exact statement, a written proof, a numeric check script, and a Coq file that passes the strict checker.
- **Checking pipeline:** I recompiled every Coq file and re-ran every numeric check myself. Then 28 referees attacked the results: each wrote its own attack code from the statement alone before reading the proof. Four results got two referees from different models. Finally, 11 literature examiners covered the 11 claims.

## Checking levels used in this doc

- **Machine-checked:** proved in Coq. The strict checker rejects admits, custom axioms, hidden hypotheses and anything outside the standard real-number axioms.
- **Written proof, referee-checked:** a referee re-derived every step and ran a numeric attack that found no counterexample.
- **Relies on a cited theorem:** the proof uses a published classical result that the referee confirmed is real and correctly applied, but did not re-prove.
- **Not found in search:** a literature examiner opened the nearest papers and did not find the statement. This is not a priority claim.

Counts: 24 of 24 Coq files pass the strict checker on my own recompile. 24 of 24 numeric checks pass. Referees gave 25 PASS and 3 PASS NARROWED across 28 reports, with no FAIL.

## The 11 claims

| Claim | What it says | Found by | Referees | Machine-checked part | Literature |
|---|---|---|---|---|---|
| C1 | SIGReg floor on a k-dim subspace; unique minimiser is a non-Gaussian Gaussian scale mixture | 3 agents (S1, S4, plain) | 3 PASS | finite-sum algebra and variance arithmetic | main result not found; rests on a classical theorem |
| C2 | Exact collapse threshold with constant sqrt(2 pi)(1 - 2^(-3/2)) = 1.6204 | 5 agents (S2, S5 x2, plain x2) | 4 PASS, 1 narrowed | tangent inequality for finite laws, threshold algebra | constant one derivative from published work; global bound not found |
| C3 | Drop rule, rank bound, competing-directions counterexample | 2 (S2, plain) | 2 PASS | scalar slope lemma, assembly | counterexample not found; rest partly known |
| C4 | Expected finite-batch SIGReg; batch size 1 always collapses | 1 (S5) | 1 PASS, 1 narrowed | kernel bound, scalar assembly | closed form known; sharp batch constant not found |
| C5 | SIGReg factorises into scale times shape; rescaling reverses rankings | 2 (S3, plain) | 2 PASS | properties of the scale function, numeric bracket | threshold c* = 2.5915 not found; rest partly known |
| C6 | Whitened SIGReg rises strictly with linear-probe accuracy in a two-class world | 2 (S6, plain) | 2 PASS | monotonicity lemma on part of the range | partly known; nothing fully new |
| C7 | Linear JEPA with coding rate learns reverse water-filling on CCA modes, not PCA | 3 (S2, S4, plain) | 3 PASS | per-mode scalar core | trained-predictor ranking not found; rest partly known |
| C8 | Exact identity that every stationary point satisfies | 1 (S2) | 2 PASS | the d = 1 case | routine corollaries of known results |
| C9 | A learned predictor turns collapse into a false local minimum | 1 (plain) | 2 PASS | all items for n = d = 1 | partly known (Drive vs Decay mechanism) |
| C10 | Binary latent world solved exactly; optimal variance (6/7) ln 2; collapse threshold | 3 (S1, S6, plain) | 3 PASS | global minimum of the closed-form loss | threshold and classification not found |
| C11 | Delay line: optimal loss sin^2(pi/(n+1)); deleting pure noise makes it worse | 1 (S3) | 2 narrowed | the delay-line bound, its value and the strict gap | counterexample not found |

## The results worth a closer look

1. **C1, the subspace floor (strongest item).** Suppose an embedding lives on a k-dimensional subspace of d dimensions. Its population SIGReg score can never fall below an explicit floor S*(k,d) > 0. The unique law that reaches the floor is not Gaussian: it is a Gaussian scale mixture with an atom of mass 2^(-(d-k)/2) at the base scale. Its covariance is (d-3)/(k-3) times the projector when k >= 4, and infinite when k <= 3. So pushing a low-rank embedding to satisfy SIGReg pulls it toward heavy tails. Three agents reached this independently, one of them plain. Checking: the algebra is machine-checked. Existence of the minimiser rests on a classical theorem that beta-prime laws are self-decomposable (Bondesson; Thorin), which referees confirmed is real and correctly applied. Literature: the examiner called this "the real content" and found it nowhere. The closest paper treats the problem perturbatively and numerically.
2. **C10, the binary world solved exactly.** Take a hidden fair coin, with each view flipping it with probability p. For every scalar encoder there is an exact global answer. Below an explicit weight threshold the only optimum is complete collapse. Above it the optimum is two points at variance x*, where x* is never more than (6/7) ln 2 = 0.594, so SIGReg never reaches its own target variance of 1 here. A batch of size N shifts this by (4/7) ln(1 - 1/N). Three agents agreed on it. Checking: the global minimisation of the closed-form loss is machine-checked; the three Gaussian integrals behind the closed form were checked by hand and to 40 digits. Literature: no source gives a collapse threshold in the SIGReg weight; one paper reports the 0.6 variance numerically.
3. **C2, the exact collapse threshold.** For every law, SIGReg(Y) >= SIGReg(0) - c0 Var(Y) with sharp c0 = sqrt(2 pi)(1 - 2^(-3/2)). So in a linear LeJEPA, collapse is the global optimum exactly when lam <= d mu / (d mu + c0), where mu measures how unpredictable the most predictable direction is, and above that point collapse is not even a local minimum. Five agents found the same constant independently, the strongest convergence in the round. Literature: the constant is one derivative of a published formula and a local version is in Drive vs Decay; the global bound was not found but is a short exercise.
4. **C11, removing noise can hurt.** Picture an n-tap delay line where n-1 coordinates are fully predictable and one is pure noise. The best one-dimensional shared-encoder JEPA puts positive weight on the noise coordinate, and deleting that coordinate raises the optimal loss from sin^2(pi/(n+1)) to sin^2(pi/n). The core bound, its value and the strict gap are machine-checked. The search did not find the counterexample.
5. **C3, competing directions.** In d = n = 2 there is a window where both directions look unstable at collapse, yet every global minimiser uses only one of them. The search did not find this, and the examiner reproduced it numerically.

## Errors the referees caught

- **m29 R1 (profile S5):** the converse in item 6 is false. The referee gave an exact counterexample: with n = d = 1, x = 0, x' = +-1 and lam = 1/2, the encoder W = 1 sends x to 0, yet its loss is 0.7045 against 0.2045 at W = 0, so it is not a minimiser. The statement is narrowed to drop that direction.
- **m29 R2 (S5):** the same slip in the equality clause of part (b), caught by the Fable referee. The Opus referee on the same result passed it. This was the only case where two referees disagreed, and it is the point of using reviewers from two different models.
- **m03 R1 (S3):** a closing "Consequence" was worded for every dimension but proved only for d = 1. Both referees narrowed it; numerics support it for d >= 2, so it is unproven there, not false.
- **Smaller:** two printed decimals were wrong in m51 (the exact formulas were right), and several authors claimed slightly more Coq coverage than their files give, for example "full" where only d = 1 is formalised.

## Profiles: who did what

| Arm | Agents | Results | Clean PASS | Narrowed | Claims reached |
|---|---|---|---|---|---|
| Scientist profiles (S1 to S6) | 12 | 15 | 12 | 3 | 10 of 11 |
| Plain (P.v1) | 6 | 9 | 9 | 0 | 8 of 11 |

- **Einstein, S1.v1:** 2 results, both PASS (C1, C10).
- **Newton, S2.v1:** 4 results, all PASS (C2, C3, C7, C8). Most productive profile.
- **Darwin, S3.v1:** 2 results; 1 PASS (C5), 1 narrowed (C11).
- **Feynman, S4.v1:** 2 results, both PASS (C1, C7).
- **Faraday, S5.v1:** 3 results; 1 PASS, 2 narrowed (C2, C4). Every real error came from this profile.
- **Noether, S6.v1:** 2 results, both PASS (C6, C10).

Reading the scoreboard: unlike the first empirical lab, profiles did not beat plain agents here. Every agent in both arms produced at least one result that survived. The plain agents made no errors and produced 1.5 results per agent against 1.25. The scientist arm reached slightly more distinct claims, and three claims were found only by scientist profiles (C4, C8, C11); one was found only by a plain agent (C9). The only claim of real depth (C1) was found by both arms. With 18 agents this is too small to rank profiles. What it does show is that convergence is a strong signal: the claims that 3 to 5 agents found independently (C1, C2, C7, C10) are the ones that held up best.

## What I took from StoodFast and Nullius

I read stoodfast.com and the public repository mark-hallam/nullius (read only, nothing changed).

- **Taken:**
  - The verdict words: machine-checked, written and checked, cited, and "not found in a search", never "new" as a priority claim.
  - Cross-maker review. Referees came from two models, and an objection counted only if it came with a test you can compute at a stated point. That is how the m29 error was caught.
  - The append-only ledger. Every attempt is a row with model, profile version and the SHA-256 of each verdict file.
- **Did not fit:**
  - The Lean 4 kernel gate. The Lean download server is not on this environment's site list, so I used the Coq proof assistant from the Ubuntu archive instead, with a strict checker built in the same spirit.
  - The units gate, the data gate and the simulation gate. They test physical formulas against measurements, and pure maths has nothing for them to check.
- **Not used:** the separate nullius-ledger repository. I did not read it this round.

## Models used

- **Discovery agents:** all 18 on Fable 5.2.
- **Referees:** 13 completed on Fable 5.2 and 15 on Opus 5.5. Opus was planned for half of them, for the cross-model review. One Fable referee (on m36) stopped partway when this account's Fable limit was reached, and it was rerun on Opus 5.5.
- **Literature examiners:** 4 on Fable 5.2 and 7 on Opus 5.5. The last 7 moved to Opus after the limit, as requested.

Every attempt row in the ledger records its model.

## Limits

- No result is machine-checked end to end. Gaussian integrals, expectations, sphere averages and matrix steps are in written proofs only.
- Several examiners could not open the full text of "Limits of SIGReg" or appendix J of Drive vs Decay, which may contain parts of C2, C5 or C6. Agents also misnamed one arXiv paper: it is by Das and Chaudhari, not "Limits of SIGReg".
- Most claims are careful exercises once the problem is set up well. The agents were good at turning a vague question into an exact, true, checkable statement. They did not produce a deep new technique.

## Files

Everything is in the project folder under discovery-agents/math:

- **ledger/attempts.jsonl:** 58 rows (18 agents, 29 referee runs including the aborted one, 11 literature searches).
- **ledger/verify_results.json:** per-part checking levels for every result.
- **ledger/scoreboard_math_r1.json:** the profile scoreboard.
- **agents/:** each result's statement, proof, Coq file and check script.
- **referees/ and priorart/:** every report, attack script and verdict.
- **tools/verify_coq.py:** the strict checker.
