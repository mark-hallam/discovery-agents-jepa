# Scientist profiles JEPA lab: results

Dec 15, 2026 @Mark

Agents given scientist method profiles made all 5 verified discoveries in this lab; plain and control agents made none, at the same budget of 36 attempts each (one-sided Fisher test p = 0.003, or p = 0.005 counting agents instead of attempts). The best find, a JEPA whose collapse-prevention term is swapped for a coding-rate (log-det) term, scores 0.917 against 0.865 for PCA-16 and 0.795 for our starting JEPA, on 5 fresh seeds.

The profiles did not make the average idea better: mean scores were about the same across arms. They made the spread wider, with more broken attempts and more winners, which is what Simonton's equal-odds rule predicts. Treat this as a strong first signal on one small task, not proof.

## Setup

The problem: train a JEPA (joint-embedding predictive) encoder on the 1,797 sklearn handwritten digits, on CPU in 30 seconds, giving a 16-number embedding. The bar to beat is PCA-16, a plain linear method, which scores 0.867 on the check. Our LeJEPA-style starting point with SIGReg scores about 0.80, so a JEPA that beats PCA at 16 dimensions is a real result, not a formality.

The check (hidden from agents): freeze the encoder, fit a logistic-regression probe on 10 labelled images per digit, score on 497 held-out images, average over 5 random label draws. Agents never saw a score from it during their own round. They only had a smoke test for shape and speed.

Rules for every candidate: stay JEPA (no pixel reconstruction), a learned encoder (no fitted PCA, whitening or kNN features as the embedding), no labels or outside data, at most 16 dimensions and 1M parameters, inside the time budget.

| Arm | Agents | What they were told |
| --- | --- | --- |
| Scientist | 6 | A shared serial-discoverer core plus one of six scientist method profiles |
| Control | 6 | The same format, but a non-scientist working style (hotel manager, coach, accountant and so on) |
| Plain | 6 | The task only, no profile |

Each agent made 3 candidates per round over 2 rounds: 108 attempts in all, 36 per arm, same model, same task text, same budget. In round 2 each agent saw its own arm's round-1 ideas with their scores, as a stepping-stone archive. Arm labels were hidden behind random agent ids, and idea families were coded blind by a separate agent.

## Results by arm

The scientist arm had the same average as the others but a much wider spread, and only it produced verified finds.

| Measure (36 attempts per arm) | Scientist | Plain | Control |
| --- | --- | --- | --- |
| Verified finds (beat PCA-16 on 5 fresh seeds) | 5 | 0 | 0 |
| Agents with a verified find | 4 of 6 | 0 of 6 | 0 of 6 |
| Above PCA-16 on the 2-seed screen | 9 | 1 | 0 |
| Best screen score | 0.919 | 0.883 | 0.842 |
| Mean screen score | 0.796 | 0.822 | 0.772 |
| Broken attempts (below 0.746) | 5 | 1 | 6 |
| Spread of scores (SD) | 0.117 | 0.035 | 0.109 |
| Distinct idea families (blind coded) | 21 | 13 | 16 |
| Mean novelty score (0 to 2, blind coded) | 0.89 | 0.39 | 0.19 |

By round, the scientist arm went from 0 above PCA in round 1 (mean 0.756, 4 broken) to 9 above PCA in round 2 (mean 0.836, median 0.864). Plain improved a little (best 0.858 to 0.883); control stayed below PCA in both rounds. A permutation test with the agent as the unit gives p = 0.002 for the scientist arm's count above PCA and p = 0.53 for any difference in mean score.

## Verified finds

A verified find is a candidate whose whole 95% interval over 5 fresh seeds (never used during the lab) sits above PCA-16, with no rule flag from the blind coder. The 11 best screen candidates were re-run, including the best plain and best control attempts.

*Chart: Verified finds against PCA-16 (Lab ledger, confirm\_summary.json · seeds 6101 to 6105 · PCA and raw pixels scored on the same seeds)*

The top three beat even the raw 64-pixel image (0.884) using 16 numbers. They also lead on the full-label probe: 0.957, 0.953 and 0.952 against 0.934 for PCA-16. The best plain candidate fell from 0.883 on the screen to 0.865 on fresh seeds, level with PCA, which is the usual winner's curse; the scientist winners held their screen scores.

An audit of the five verified winners found no fitted PCA, whitening, eigen-decomposition, label use or data reads: each encoder is learned from latent prediction plus a regulariser. One note: the Newton winner set one penalty weight from a pixel-covariance calculation done offline, which shapes a hyperparameter, not the embedding.

## Why the scientist arm won

In round 1, only scientist agents questioned the given that the embedding should look like an isotropic Gaussian, which is what SIGReg forces. Four of the six did it independently: two proposed an uneven (anisotropic) target spectrum, one replaced SIGReg with a moments-only term, one tried whitening. No plain or control agent touched that assumption; they tuned masking, augmentation, schedules and heads.

That matches the shared-core instruction "name the assumption everyone takes for granted". Most round-1 attempts that questioned it still failed (the whitening one broke at 0.282), which is why the arm's round-1 mean was low. But the Feynman agent's moments-only regulariser (0.860 on the screen) became the stepping stone: through the arm's archive it ended up in most round-2 winners, and the same agent's second formulation of the objective as a coding rate became the best find.

The winners also use two other round-1 ideas. Predicting the clean image's latent from a masked view was found in all three arms. Predicting the latent of a blended pair of images (superposition, borrowed from linear-systems physics) came only from the Darwin agent. The plain arm had the clean-target idea but never changed the regulariser, and its best round-2 idea (warp augmentation) did not hold up on fresh seeds.

This is the Simonton picture in miniature: same hit rate per idea on average, more varied and more radical ideas, more breaks, and the few hits are larger.

## How confident we can be

Moderately. The direction is clear and the finds are real on fresh seeds, but the sample is small and some parts of the design flatter the scientist arm.

- **Few independent lineages:** round-2 agents in an arm shared an archive, so the 5 finds trace back to a handful of round-1 ideas, mainly one (the moments-only regulariser). Counting agents still gives p = 0.005, but 6 agents per arm is small.
- **One task, one model:** a 30-second digits problem with a single model behind every agent. The effect may not carry to larger JEPA problems or other models.
- **Profile wording is not blind:** I wrote the profiles knowing the hypothesis. The scientist core says "question the given" and the controls say "prefer proven settings", so part of the effect may be the explicit instruction, not the scientist framing.
- **Equal budget, not equal effort:** each agent had the same candidate count and time budget, but agent runtime and tokens were not capped equally.
- **Rule edges:** the blind coder flagged 8 of 108 attempts (6 using pixel-space nearest neighbours to pick view pairs, 1 contrastive loss, 1 distance-matching to pixels). None of the 5 verified finds is flagged.
- **Protocol slips:** about 10 agents timed full 30-second training runs outside the smoke test and one read the evaluator file in round 2. None saw an accuracy number, so I kept their attempts and logged the slips.
- **Prior art not checked:** coding-rate terms (MCR2) are known in self-supervised learning. Using one in place of SIGReg in a JEPA may already be published; it needs a literature check before calling it new.

## The profiles

Each profile is a set of method commitments, not a costume: the scientist's name labels the method, and agents were told not to role-play.

Shared core in every scientist profile, drawn from Simonton's equal-odds rule and the habits of people who made many discoveries:

- Generate many ideas before committing, and expect most to fail.
- Throw out your own weak ideas; keep the ones that change something fundamental.
- Bring in a tool from a different field.
- Name the assumption everyone takes for granted and ask what happens if it is false.

| Profile | Method commitment |
| --- | --- |
| S1 Einstein | Start from a principle the system must obey, run a thought experiment, drop the given everyone assumes |
| S2 Newton | Find one law that explains several symptoms, write it down mathematically, set numbers from the derivation |
| S3 Darwin | Treat ideas as a population, borrow a mechanism from a distant field, change what is selected for |
| S4 Feynman | Re-derive from scratch, look for a second formulation of the same objective, try the odd simple version first |
| S5 Faraday | Follow the anomaly in the baseline, build the simplest test of one effect, visualise what happens |
| S6 Noether | Find the transformations and invariants of the problem and build them in by construction |
| C1 to C6 controls | Hotel operations manager, sports coach, retail merchandiser, civil engineer, accountant, gardener: same length and format, varied method, no discoverer traits |
| Plain | No profile, task text only |

The full text is in profiles.md in the lab folder (see Files).

## What to scale next

Scale the scientist arm, but run the next round as a test of which ingredient matters, so the swarm is built on the cause rather than the label.

1. **Isolate the trait:** add an arm with only the shared core (many ideas, self-filter, borrow a tool, question the given) and no scientist names, and a plain arm told only to question one assumption. If either matches the scientist arm, the swarm prompt can be that short.
2. **More independent lineages:** 20 or more agents per arm with no shared archive in round 2, plus a shared-archive arm, to separate profile effect from archive effect.
3. **Second JEPA task:** repeat on a harder problem (for example CIFAR-10 patches or a small video set) with the same hidden-seed check, to see if the effect transfers.
4. **Follow up the best find:** check prior work on coding-rate terms in JEPAs, then test the coding-rate regulariser against SIGReg at larger scale.
5. **Keep the ledger:** every attempt is already logged with its prompt, code hash and scores, so the swarm can learn which profiles produce verified finds over time.

## Files

Everything is in the project folder under discovery-agents/lab, so any attempt can be replayed or re-scored.

| What | Where |
| --- | --- |
| Profiles, full text | profiles.md |
| Task given to agents | task\_prompt.md |
| Exact prompt per agent and round | ledger/prompts |
| Every attempt with arm, idea, family, scores | ledger/attempts.jsonl |
| Raw screen and confirmation scores | ledger/screen\_r1.jsonl, screen\_r2.jsonl, confirm.jsonl |
| Arm statistics and confirmation summary | ledger/arm\_stats.json, ledger/confirm\_summary.json |
| Blind idea coding | ledger/coding |
| Agent id to arm key | ledger/agent\_map.json |
| All 108 candidate programs | candidates/r1 and candidates/r2 |
| Check, baseline and scripts | harness |
