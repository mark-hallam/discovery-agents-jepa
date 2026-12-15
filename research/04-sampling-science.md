# 04. Sampling science: why the same model sometimes succeeds, and how to harvest the variance

Research date: 2026-12-13. Scope: repeated sampling and pass@k scaling, test-time compute, whether RL narrows exploration, diversity and mode collapse, heavy-tailed outcomes, and rare-event statistics. Ends with design rules for a discovery swarm.

Evidence labels:
- [paper] read directly in the primary source (arXiv abstract or HTML full text) at the URL given.
- [secondary] read in a secondary source (blog, summary, discussion page).
- [my inference] my own reasoning or calculation, not a claim made by any source.

Caveat on method: most numbers below come from the arXiv abstract or HTML full text, read through a page-summarising fetch tool. Where a figure appears only in a plot, it is marked as unavailable rather than guessed. Several 2026 preprints cited here are recent and not yet widely replicated.

---

## 0. The one-paragraph model

A model given a hard problem does not have "an answer"; it has a probability p of producing a correct answer on each independent attempt. For most problems in a hard set, p is small but not zero, and the distribution of p across problems is heavy-tailed (lots of problems with tiny p). Per problem, the chance of at least one success in k attempts is 1 - (1 - p)^k, which rises exponentially fast once k is near 1/p. Averaged across many problems with heavy-tailed p, that aggregate becomes a power law in k. So "usually fails, sometimes succeeds" is the expected behaviour of a low-p problem, and the lever is to (a) draw enough independent attempts to cover 1/p, (b) keep attempts genuinely different so p is not collapsed to zero by mode collapse, and (c) have a selector that can tell the rare success from the many failures. Most of the literature since 2024 is about which of these three is the binding constraint, and the answer is increasingly "the selector" [my inference, synthesising sections 1 to 5].

---

## 1. Repeated sampling, best-of-N and pass@k scaling

| # | Claim | Number | Source | Label |
|---|---|---|---|---|
| 1.1 | Coverage (fraction of problems solved by any sample) keeps rising across four orders of magnitude of sample count. | Measured from 1 to 10,000 samples. | https://arxiv.org/abs/2407.21787 (Brown et al., "Large Language Monkeys", 2024) | [paper] |
| 1.2 | Coverage vs samples is often log-linear and fits an exponentiated power law c ≈ exp(a·k^b). | Fit over 40 log-spaced k from 0 to 10,000 with SciPy curve_fit; fit least exact on MiniF2F-MATH. | https://arxiv.org/html/2407.21787 | [paper] |
| 1.3 | Repeated sampling on SWE-bench Lite with an open model beats single-attempt frontier SOTA. | DeepSeek-Coder-V2-Instruct: 15.9% at 1 sample, 56% at 250 samples, vs 43% single-attempt SOTA at the time. | https://arxiv.org/abs/2407.21787 | [paper] |
| 1.4 | Very weak models still reach high coverage given enough samples. | Gemma-2B on CodeContests: 0.02% pass@1 to 7.1% pass@10k (over 300x). Pythia-160M on MATH: 0.27% to 57% at 10k. Llama-3-8B-Instruct on MATH: 82.9% at 100 samples to 98.44% at 10,000. | https://arxiv.org/html/2407.21787 | [paper] |
| 1.5 | Cheaper model, more samples, can beat a frontier model on cost and quality. | SWE-bench Lite (Moatless Tools): DeepSeek-Coder-V2 x5 attempts 29.62% at $10.8; GPT-4o x1 24.00% at $39 (3.6x cost); Claude 3.5 Sonnet x1 26.70% at $51 (4.7x cost). | https://arxiv.org/html/2407.21787 | [paper] |
| 1.6 | Coverage/selection gap: without an automatic verifier, majority vote and reward-model selection plateau. | Llama-3-8B-Instruct on MATH: majority vote and RM selection improve only from 40.50% to 41.41% while coverage climbs toward 98%; plateau around 100 samples ("several hundred" in abstract). | https://arxiv.org/html/2407.21787 | [paper] |
| 1.7 | Verifiers are themselves noisy. | 11.3% of SWE-bench Lite problems have flaky tests; 35 of 122 CodeContests problems with Python3 solutions have reference solutions that fail their own tests. | https://arxiv.org/html/2407.21787 | [paper] |
| 1.8 | Per problem, failure rate falls exponentially in attempts; across a suite, -log(avg success) is a power law. The bridge is a heavy-tailed distribution of single-attempt success probabilities: a small fraction of very-low-p problems dominate the aggregate. | Their forecasting method gives about an order of magnitude lower relative error in the exponent, equivalent to 2 to 4 orders of magnitude less inference compute. | https://arxiv.org/abs/2502.17578 (Schaeffer et al., "How Do Large Language Monkeys Get Their Power (Laws)?", 2025) | [paper] |
| 1.9 | With imperfect verifiers (limited unit tests), resampling has a hard ceiling: false positives cannot be resampled away. Optimal number of samples is often under 10; past that, curves bend down. A weaker model cannot match a sufficiently strong model's single-sample accuracy by resampling. | Optimal k often < 10 (HumanEval, MBPP). | https://arxiv.org/abs/2411.17501 (Stroebl et al., "Inference Scaling fLaws", 2024) | [paper] |
| 1.10 | Voting is non-monotonic in number of LLM calls: more calls help easy queries and hurt hard ones, so aggregate accuracy rises then falls. Optimal call count can be estimated from a small sample. | No headline numbers in abstract. | https://arxiv.org/abs/2403.02419 (Chen et al., "Are More LLM Calls All You Need?", 2024) | [paper] |
| 1.11 | Smaller model plus better inference algorithm is Pareto-optimal; Llemma-7B with tree search beats Llemma-34B across strategies on MATH. | Qualitative in abstract. | https://arxiv.org/abs/2408.00724 (Wu et al., "Inference Scaling Laws", 2024) | [paper] |

Worked consequence [my inference]: if one problem has p = 0.001 per attempt, coverage is 9.5% at k = 100, 63% at k = 1,000, and 99.995% at k = 10,000 (computed as 1 - (1 - p)^k). At p = 0.01 the same numbers are 63%, ~100%, ~100%. This is why "usually fails" and "solved by the swarm" are compatible.

Why majority vote plateaus [my inference, consistent with 1.6 and 1.10]: voting picks the modal answer. On a hard problem the correct answer is by definition not the mode, so more votes entrench the wrong mode. Voting only helps where p > the probability of any single wrong answer.

---

## 2. Test-time compute: search, long reasoning, parallel vs sequential

| # | Claim | Number | Source | Label |
|---|---|---|---|---|
| 2.1 | Compute-optimal allocation of test-time compute per prompt beats best-of-N baseline. | Over 4x more efficient than best-of-N. | https://arxiv.org/abs/2408.03314 (Snell et al., 2024) | [paper] |
| 2.2 | In FLOPs-matched comparison, test-time compute lets a smaller model beat a 14x larger model, but only where the small model already has a non-trivial success rate. Effectiveness of each method depends critically on prompt difficulty. | 14x | https://arxiv.org/abs/2408.03314 | [paper] |
| 2.3 | Pure RL on verifiable rewards produces long-reasoning behaviour (reflection, verification, strategy change) and large accuracy gains. | DeepSeek-R1-Zero AIME 2024 pass@1: 15.6% at start of RL to 77.9% at end; 86.7% with self-consistency voting. DeepSeek-R1 final: AIME 2024 79.8, MATH-500 97.3. Max generation length 32,768 tokens, raised to 65,536 after step 8.2k. | https://arxiv.org/html/2501.12948 (DeepSeek-R1; Nature 645, 2025) | [paper] |
| 2.4 | Longer reasoning can reduce accuracy (inverse scaling) on tasks with distractors, spurious features, and multi-constraint deduction. Failure modes differ by model family (distraction, framing overfit, spurious correlation drift). | Qualitative. | https://arxiv.org/abs/2507.14417 ("Inverse Scaling in Test-Time Compute", 2025) | [paper] |
| 2.5 | Sequential reasoning shows "tunnel vision": early imperfect steps lock the model into a path, so extra sequential tokens give marginal gains. Native parallel thinking (8 paths, then merge) beats sequential. | +12.3% (1.5B) and +7.5% (7B) average accuracy with 8 parallel paths; ~7.1% latency overhead. Compute matching not confirmed from abstract. | https://arxiv.org/abs/2509.04475 (ParaThinker, 2025) | [paper] |
| 2.6 | AlphaEvolve (LLM proposals + automated evaluators in an evolutionary loop) found new results on open problems, e.g. 4x4 complex matrix multiplication with 48 scalar multiplications, first improvement in 56 years over Strassen in that setting. | 48 multiplications. | https://arxiv.org/abs/2506.13131 (AlphaEvolve, 2025) | [paper] |
| 2.7 | Applied to 67 problems across analysis, combinatorics, geometry and number theory, AlphaEvolve rediscovered best known solutions in most cases and improved several. | 67 problems; exact counts not in abstract. | https://arxiv.org/abs/2511.02864 (Georgiev, Gómez-Serrano, Tao, Wagner et al., 2025) | [paper] |

Synthesis [my inference]: test-time compute works through two channels. Sequential (longer chains, revisions) raises p on problems that are "almost solvable"; parallel (independent attempts) harvests variance on low-p problems. Snell's difficulty result (2.2), tunnel vision (2.5) and inverse scaling (2.4) together say: do not pour all budget into one long chain on a hard open problem; split it into many independent, moderately long chains.

---

## 3. Does RL narrow exploration?

| # | Claim | Number | Source | Label |
|---|---|---|---|---|
| 3.1 | RLVR models beat their base model at small k, but base models win at large k ("tens or hundreds"). Coverage and perplexity analyses suggest RLVR reasoning is bounded by the base model. Six RLVR algorithms perform similarly and are far from the base-model upper bound. Distillation, unlike RLVR, does add new reasoning patterns. | NeurIPS 2025 oral. | https://arxiv.org/abs/2504.13837 (Yue et al., 2025) | [paper] |
| 3.2 | Problem-level overlap: almost nothing is solved by RLVR that the base model cannot solve. | AIME24 (pass@1024): both 63.3%, base only 13.3%, RLVR only 0.0%, neither 23.3%. MATH500 (pass@128): both 92.4%, base only 3.6%, RLVR only 1.0%, neither 3.0%. | https://arxiv.org/html/2504.13837 | [paper] |
| 3.3 | Size of the large-k reversal. | Minerva, Qwen2.5-32B: base beats RLVR by ~9% at k=128. Oat-Zero and DAPO-32B start ~30% above base at k=1, then base overtakes. Training pass@1 rose 26.1 to 42.5 while pass@256 fell. | https://arxiv.org/html/2504.13837 | [paper] |
| 3.4 | Raising temperature on the RL model to match base-model entropy helps a little but does not close the gap; adding a small KL penalty (0.001) keeps pass@1 but lowers pass@128. | Exact values only in figures. Settings: T=0.6, top-p 0.95, 16,384 max tokens. | https://arxiv.org/html/2504.13837 | [paper] |
| 3.5 | Rebuttal: prolonged RL (ProRL) with KL penalty and periodic reference-policy resets expands the boundary; some tasks go from near-zero base pass@k to high accuracy. Gains are largest where the base model is weakest (significant negative correlation between base pass@128 and improvement). On some math tasks with high base pass@128, boundary gains were flat or diminished. | 2,000+ steps, ~16k H100 GPU-hours, 136K problems. Pass@1 vs DeepSeek-R1-Distill-Qwen-1.5B: math 60.14 vs 44.45, code 37.49 vs 23.08, GPQA 41.78 vs 15.86, IFEval 66.02 vs 44.05, Reasoning Gym 59.06 vs 4.24. boxnet 0.00 to 7.91. | https://arxiv.org/abs/2505.24864 and https://arxiv.org/html/2505.24864 (ProRL, NVIDIA, 2025) | [paper] |
| 3.6 | Mechanism for shrinkage: negative interference between problems and a winner-take-all effect, because on-policy sampling rarely samples low-likelihood correct solutions and all-wrong prompts give no gradient. Fix (SELF: train only on problems the greedy answer gets wrong, plus forward-KL to base) recovers large-k coverage. | Interference vs pass@128 change correlation 0.50 to 0.59. Standard training pass@256 drops below base after ~300 steps. Qwen2.5-Math-1.5B AIME24: base pass@1024 75.86% / pass@1 9.73%; GRPO 67.77% / 15.16%; SELF 80.94% / 14.33%. | https://www.alphaxiv.org/abs/2510.02230 ("The Reasoning Boundary Paradox", 2025) | [secondary] (read on alphaXiv summary page of the arXiv paper) |

Reading of the debate [my inference]: both camps agree on the shape. Standard RLVR trades large-k coverage for small-k reliability; prolonged or deliberately exploration-preserving RL (KL to base, resets, training on unsolved problems) can push the boundary outward, mainly on domains where the base model was weak. For a discovery swarm the practical point is that the most RL-polished model is not automatically the best explorer at k in the hundreds or thousands; this must be measured per task.

---

## 4. Diversity and mode collapse

| # | Claim | Number | Source | Label |
|---|---|---|---|---|
| 4.1 | RLHF generalises better than SFT out of distribution but significantly reduces output diversity across several metrics: a generalisation vs diversity trade-off. | Numbers not in abstract. | https://arxiv.org/abs/2310.06452 (Kirk et al., 2023/ICLR 2024) | [paper] |
| 4.2 | Mode collapse is partly caused by typicality bias in human preference data: annotators favour familiar text. | Typicality coefficient α ≈ 0.57 ± 0.07 (Llama-3.1-405B reference) and 0.65 ± 0.07 (GLM-4.5), p < 10^-14, from 6,874 correctness-matched HelpSteer pairs. | https://arxiv.org/html/2510.01171 (Verbalized Sampling, 2025) | [paper] |
| 4.3 | Verbalized Sampling (ask for N responses with their probabilities) restores diversity without hurting factual accuracy or safety; larger models benefit more. | 1.6x to 2.1x diversity over direct prompting in creative writing; recovers 66.8% of base-model diversity lost after alignment; human evaluation +25.7%. | https://arxiv.org/abs/2510.01171 and https://arxiv.org/html/2510.01171 | [paper] |
| 4.4 | Temperature is a weak creativity knob: weakly correlated with novelty, moderately correlated with incoherence, no relation to typicality or cohesion. | Coefficients not in abstract. | https://arxiv.org/abs/2405.00492 (Peeperkorn et al., ICCC 2024) | [paper] |
| 4.5 | min-p sampling (truncation threshold scaled by top-token probability) improves quality and diversity together, most at high temperature; tested on GPQA, GSM8K, AlpacaEval creative writing, 1B to 123B models; humans preferred it. | Scores not in abstract. | https://arxiv.org/abs/2407.01082 (Nguyen et al., 2024/ICLR 2025) | [paper] |
| 4.6 | Intra-model repetition is severe even with aggressive sampling. | 50 responses per query: with top-p 0.9, T=1.0, average pairwise similarity > 0.8 in 79% of cases. With min-p at T=2.0, 81% of pairs > 0.7 and 61.2% > 0.8. | https://arxiv.org/html/2510.22954 ("Artificial Hivemind", NeurIPS 2025) | [paper] |
| 4.7 | Inter-model homogeneity: different labs' models converge on similar outputs. Reward models and LM judges are miscalibrated where humans disagree. | Pairwise similarity across models ~71% to 82% (e.g. DeepSeek-V3 vs qwen-max 0.82, vs GPT-4o 0.81). Dataset: 26,070 open-ended queries, 31,250 human annotations, 70+ models. | https://arxiv.org/html/2510.22954 | [paper] |
| 4.8 | LLM research ideas were rated more novel than expert ideas, but generation lacks diversity and self-evaluation fails. | Novelty (1 to 10): human 4.84, AI 5.64, AI + human rerank 5.81 (p < 0.05). Feasibility not significantly different (6.61 vs 6.34). 49 idea writers, 79 reviewers, 298 reviews. | https://arxiv.org/html/2409.04109 (Si, Yang, Hashimoto, 2024) | [paper] |
| 4.9 | Idea duplication at scale: of 4,000 seed ideas per topic, only ~200 were non-duplicate (~5%), at cosine similarity threshold 0.8 with all-MiniLM-L6-v2. Cumulative unique ideas plateau. | ~5% unique. | https://arxiv.org/html/2409.04109 | [paper] |
| 4.10 | LLM judges barely beat chance at predicting expert idea rankings. | Claude-3.5 pairwise 53.3% balanced accuracy, GPT-4o direct 50.0%, "AI Scientist" reviewer 43.3%; human-human 56.1% in the study; NeurIPS'21 66.0%, ICLR'24 71.9%. | https://arxiv.org/html/2409.04109 | [paper] |

Synthesis [my inference]: two independent effects cap swarm diversity. (a) Within a model, alignment concentrates mass on typical outputs, so naive resampling produces near-duplicates (4.6, 4.9). (b) Across models, labs converge (4.7), so "use several vendors" buys less diversity than expected. Sampling knobs (temperature, min-p) help a little; prompt-level methods (verbalized distributions, distinct personas or strategies, explicit "differ from these previous attempts") and base or less-aligned models help more. Diversity without a selector is wasted, and LLM judges are weak selectors for open-ended ideas (4.10).

---

## 5. Heavy-tailed outcomes and rare-event statistics

### 5.1 Evidence on the shape of outcome distributions

| # | Claim | Number | Source | Label |
|---|---|---|---|---|
| 5.1.1 | Per-problem single-attempt success probability is heavy-tailed across problems; this produces aggregate power-law scaling. | See 1.8. | https://arxiv.org/abs/2502.17578 | [paper] |
| 5.1.2 | In LLM evolutionary search, identical configs give very different outcomes; runs "anchor" on an early algorithm family and stall, while others succeed quickly. Bimodal-looking behaviour, no tail index fitted. | Qwen3-8B, 512 calls: Greedy 0.678 ± 0.072, Thompson allocation 0.874 ± 0.174. One run stuck near 0.82 for hundreds of generations before a jump at gen 438; a healthy run hit 0.9981 by gen 24; one run accepted nothing for 504 generations; another produced 465 zero-score children in 466 generations. Bandit allocation across K parallel trajectories: +12.3% mean fitness; moderate pools K=5 to 20 best; K=50 too shallow, K=2 too narrow. | https://arxiv.org/pdf/2605.29268 ("Compute Allocation in Evolutionary Search", 2026) | [paper] |
| 5.1.3 | Single-seed rankings of evolutionary search methods are unreliable; a few lucky seeds set the top of best-of-k; some extreme outliers were evaluator exploits. | PRISM: 1 seed spread ~0.03 between methods; at 40 seeds one method leads by ~0.53. Transaction scheduling best jumped 4,766 to 21,277 at 40 seeds, but top was an exploit (scheduling one transaction per workload, ~4x prior best). 40 seeds x 200 iterations grid; bootstrap 2,000 draws. | https://arxiv.org/html/2609.19799 ("Evolution or Illusion?", 2026) | [paper] |
| 5.1.4 | Token-fair comparison: archive-based evolution did not beat simpler searches; short independent refinement chains were best. | ALE-Bench, 40 problems, Claude Sonnet 4.6, 600k tokens: independent refinement 1560 ± 22, FlashEvolve 1542 ± 88, best-of-N 1426 ± 13, ShinkaEvolve port 1402 ± 72. Independent refinement beat best-of-N by 133 points (28/1/11 W/T/L, p = 0.010). | https://arxiv.org/html/2611.40326v1 ("Is Evolution Worth Its Tokens?", 2026) | [paper] |
| 5.1.5 | Model choice matters more than search method, then a simple greedy loop, then budget. At equal cost no published evolutionary system clearly beats greedy controls. Diminishing returns: 1,000 to 3,000 attempts tripled cost with no clear gain (Sonnet, 3 tasks). Strong-model-then-cheap-model handoff after 30 attempts matched quality at 0.16x to 0.70x price. | ShinkaEvolve needs ~2.37x tokens to reach Parallel Greedy's final score. | https://arxiv.org/html/2612.04951 ("The Economics of LLM-Driven Program Search", 2026) | [paper] |

Assessment [my inference]: there is solid evidence that per-problem difficulty is heavy-tailed (5.1.1) and that run outcomes are high-variance, often bimodal (stall vs breakthrough) (5.1.2, 5.1.3). I found no paper that fits a formal heavy-tailed distribution (tail index) to discovery outcomes across runs. "Discovery outcomes are heavy-tailed" should therefore be treated as a working hypothesis, strongly suggested but not yet measured. Also note that the extreme right tail is contaminated by evaluator exploits (5.1.3), so every outlier must be re-verified.

### 5.2 Rare-event statistics (all [my inference], standard binomial maths, computed 2026-12-13)

Probability of seeing at least one success in n independent runs with per-run success rate p is 1 - (1 - p)^n. Solving for n at confidence c gives n = ln(1 - c) / ln(1 - p) ≈ -ln(1 - c) / p.

Runs needed to observe at least one event:

| per-run rate p | 50% | 90% | 95% | 99% |
|---|---|---|---|---|
| 1 in 100 | 69 | 230 | 299 | 459 |
| 1 in 1,000 | 693 | 2,302 | 2,995 | 4,603 |
| 1 in 10,000 | 6,932 | 23,025 | 29,956 | 46,050 |

Rule of thumb: about 3/p runs for 95% confidence of seeing one event (the "rule of three"). Conversely, if you observe zero successes in n runs, the 95% upper bound on p is about 3/n: zero in 1,000 runs means p < 0.3%; zero in 3,000 means p < 0.1%.

Important corrections for real swarms:
- Independence: the formula assumes independent runs. Near-duplicate runs (section 4: 79% of same-prompt samples above 0.8 similarity; ~5% unique ideas) have an effective sample size far below n. If runs cluster into m distinct strategies, the relevant count is closer to m than n.
- Estimating p from small pilots: use exact (Clopper-Pearson) or Wilson intervals, never x/n alone. A pilot of 200 runs with 1 success gives a 95% interval of roughly 0.01% to 2.8%, so do not extrapolate budget from one lucky hit.
- Selection noise: if the verifier has false-positive rate f, expected false positives in n runs is f·n. At n = 3,000 and f = 1%, you expect ~30 false "discoveries" to sift for every true 1-in-1,000 hit (consistent with 1.9 and 5.1.3).

---

## 6. Implications for a discovery swarm: testable design rules

Each rule states the evidence, the action, and a test that would falsify it in our own setting.

1. **Budget breadth to 3/p, not to a fixed N.** Estimate per-problem p with a pilot (Wilson interval), then size the run count at about 3/p for 95% chance of one hit. Stop breadth when the coverage curve on a held-out set flattens on a log-k axis. Evidence: 1.1 to 1.4, 1.8, 5.2. Test: plot coverage vs log k on 20 benchmark problems; if the log-linear fit's slope is near zero by k = 100, breadth is not the bottleneck.

2. **Spend on verification once coverage is ahead of selection.** Track two curves: coverage (any correct in pool) and selected accuracy. When the gap exceeds ~10 points, the next dollar goes to the verifier, not more samples. Evidence: 1.6 (40.5% vs ~98%), 1.9. Test: add a stronger verifier and confirm selected accuracy rises with no new samples.

3. **Never use majority vote as the selector on hard or open problems.** Use executable or formal checks where possible; otherwise pairwise tournaments plus human spot checks. Evidence: 1.6, 1.10, 4.10. Test: on problems with base p < 0.2, compare majority vote with verifier selection; vote should plateau or fall.

4. **Cap k when the verifier is leaky.** With unit-test-style verifiers, measure the false-positive rate f first; choose k so f·k stays below the expected true hits. Evidence: 1.9 (optimal k often < 10 with weak tests), 1.7. Test: hold out stronger hidden tests; if precision falls as k grows, k is past optimum.

5. **Prefer many medium-length independent chains over one long chain.** Split sequential budget into parallel attempts of moderate depth, with a merge or select step. Evidence: 2.2, 2.4, 2.5, 5.1.4 (independent refinement beats best-of-N and archive evolution at equal tokens). Test: at a fixed token budget, compare 1 x L vs 8 x L/8 vs 64 x L/64 chains.

6. **Use a moderate pool with adaptive allocation, not a giant flat swarm.** Run K ≈ 5 to 20 trajectories per problem with bandit routing (Thompson or UCB) toward improving lines, plus a kill rule for runs that have not improved in G generations, restarting from a fresh seed. Evidence: 5.1.2 (+12.3%, stalls for 400+ generations). Test: compare fixed allocation vs bandit allocation on time-to-threshold.

7. **Keep a high-diversity generator in the mix: base or less-RL-tuned models.** For each problem class, measure pass@k at k in {1, 16, 256} for both the polished model and a base or lightly tuned sibling; allocate a share of breadth to whichever wins at large k. Evidence: 3.1 to 3.4, 3.6 (base beats RLVR at large k; RLVR solved 0.0% of AIME24 problems the base could not). Counter-evidence: 3.5 (prolonged RL helps where base is weak). Test: the crossover k on our own tasks.

8. **Inject diversity at the prompt level, not just the temperature knob.** Rotate strategies, personas, decompositions, and "unlike these previous attempts" conditioning; use verbalized-distribution prompting for idea generation; use min-p if raising temperature. Evidence: 4.3 (1.6 to 2.1x diversity, 66.8% recovery), 4.4 (temperature weak), 4.5, 4.6. Test: measure unique-cluster count per 1,000 attempts under each scheme.

9. **Measure effective sample size, not raw run count.** Deduplicate by embedding similarity (e.g. 0.8 cosine as in Si et al.) and count distinct approaches; budget and confidence calculations use the distinct count. Evidence: 4.6, 4.9 (~5% unique). Test: if the unique count saturates while raw count grows, stop generating with that prompt family and change the generator.

10. **Do not assume cross-vendor ensembles are diverse.** Measure inter-model similarity on your own prompts before paying for several vendors. Evidence: 4.7 (71% to 82% similarity across models). Test: compare unique-cluster count from one model with diverse prompts vs several models with the same prompt.

11. **Pick the model first, then a simple loop, then the budget.** Before building elaborate evolutionary machinery, beat a parallel-greedy refinement baseline at matched tokens; consider a strong-model start with cheap-model continuation. Evidence: 5.1.4, 5.1.5, 1.5. Test: any new search method must beat parallel greedy at equal tokens across at least 5 seeds.

12. **Treat every outlier as suspect until re-verified, and report distributions.** Re-run top candidates under independent, stricter evaluators to catch exploits; report median, spread and best over at least 10 seeds, not the single best run. Evidence: 5.1.3 (4x "record" was an exploit; single-seed rankings flip), 1.7. Test: fraction of top-1% candidates that survive a second, independent evaluator.

---

## 7. Open questions worth tracking (for the daily research task)

- A formal fit of the tail of discovery outcomes across runs (tail index), which no source here provides.
- Compute-matched comparisons of native parallel reasoning (ParaThinker style) vs independent sampling plus selection.
- Whether exploration-preserving RL (SELF, ProRL-style resets) lets one model serve as both reliable solver and high-diversity explorer.
- Better selectors for non-verifiable outputs, since LLM judges are near chance on expert idea ranking (4.10).

## Sources read

- https://arxiv.org/abs/2407.21787 and https://arxiv.org/html/2407.21787
- https://arxiv.org/abs/2502.17578
- https://arxiv.org/abs/2411.17501
- https://arxiv.org/abs/2403.02419
- https://arxiv.org/abs/2408.00724
- https://arxiv.org/abs/2408.03314
- https://arxiv.org/html/2501.12948
- https://arxiv.org/abs/2507.14417
- https://arxiv.org/abs/2509.04475
- https://arxiv.org/abs/2506.13131
- https://arxiv.org/abs/2511.02864
- https://arxiv.org/abs/2504.13837 and https://arxiv.org/html/2504.13837
- https://arxiv.org/abs/2505.24864 and https://arxiv.org/html/2505.24864
- https://www.alphaxiv.org/abs/2510.02230
- https://arxiv.org/abs/2310.06452
- https://arxiv.org/abs/2510.01171 and https://arxiv.org/html/2510.01171
- https://arxiv.org/abs/2405.00492
- https://arxiv.org/abs/2407.01082
- https://arxiv.org/html/2510.22954
- https://arxiv.org/abs/2409.04109 and https://arxiv.org/html/2409.04109
- https://arxiv.org/pdf/2605.29268
- https://arxiv.org/html/2609.19799
- https://arxiv.org/html/2611.40326v1
- https://arxiv.org/html/2612.04951
