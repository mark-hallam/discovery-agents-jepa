# 01. Google DeepMind discovery systems: what separates runs that discovered from runs that did not

Compiled 2026-12-13. Evidence labels: [paper] = primary paper or its supplement, [blog] = official DeepMind or Google blog, [secondary] = third-party write-up or critique, [my inference] = my reasoning, not stated by any source. Where a number is not reported, this file says "not reported". Every URL listed under a system was actually read for this file unless marked otherwise.

Pages that could not be read in this session: the Nature landing pages for FunSearch and AlphaProof (fetch error; PMC copy and the AlphaProof table page were read instead), and the full HTML of arXiv 2602.10177 (Aletheia) after two rate-limited tries (abstract page and an InfoQ write-up were used instead).

---

## 1. FunSearch

- **Name, date, sources:** FunSearch, Romera-Paredes et al., Nature, published Dec 2023.
  - Paper (PMC copy): https://pmc.ncbi.nlm.nih.gov/articles/PMC10794145
  - Supplementary Information: https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06924-6/MediaObjects/41586_2023_6924_MOESM1_ESM.pdf
- **What was discovered:**
  - Cap set in dimension n = 8 of size 512, larger than previously known [paper].
  - Cap set capacity lower bound raised from 2.2180 to 2.2184 via admissible set I(12,7); full-size I(15,10) gives C >= 2.219486; partial A(24,17) of size 237,984 gives 2.2202 [paper].
  - Online bin packing heuristics beating first fit and best fit on OR and Weibull benchmarks (for example Weibull 100k: 0.03% excess bins vs 3.79% best fit) [paper].
  - Significance: modest but real improvements on a well-studied extremal combinatorics problem; the output is an interpretable program, not just an object [paper]. No major critique read for this file.
- **Setup:**
  - Model: Codey (PaLM 2 family), pretrained, not fine-tuned, chosen for fast inference over higher quality [paper].
  - Search: evolutionary, island model. 10 islands [paper, SI Table E.2]. Every 4 hours the worst half (m/2) of islands are discarded and reseeded from the best of the survivors [paper].
  - Prompt construction: "best-shot prompting". k = 2 previously evolved programs sampled from one island, sorted by score, placed in the prompt as versions v0, v1, and the model writes v2. k = 2 chosen because "two functions lead to better results compared to just one" [paper].
  - Program "skeleton": the LLM evolves only a small priority function inside a fixed hand-written solver [paper].
  - Sampling: temperature 1.0, nucleus p = 0.95, 4 samples per prompt [paper, SI E.1]. Cluster sampling temperature T0 = 0.1 with period 30,000; program temperature 1.0 [paper, SI E.1].
- **Scale:**
  - Total samples per experiment "on the order of 10^6" [paper]. The main I(15,10) run generated about 2 million programs [paper, SI A.5].
  - Typical distributed setup: 15 samplers and 150 CPU evaluators (SI table lists 140 evaluators; problem-specific overrides up to 420) [paper].
  - Compute cost in dollars or hours: not reported.
  - **Success rate across runs:** cap set n = 8, only **4 of 140 experiments** reached size 512 ("less than 1/30") [paper, SI A.3]. I(12,7): 3 of 5 runs reached the full set. I(15,10): 2 of 5. A(24,17): partial in all 5, but all 15 admissible-set runs beat the previous lower bound. Bin packing Weibull: 10 of 10 runs beat both baselines (0.44% +/- 0.11% excess bins) [paper, SI A.3].
- **Verifier/evaluator:** Fully automated Python evaluator that runs the generated function inside the skeleton and scores the resulting object (cap set size, admissible set size, excess bins). Timeout 30 s and 2 GB memory by default; 120 s / 5 GB for admissible sets; 300 s for bin packing; 900 s / 64 GB for one Shannon capacity problem [paper, SI E.1]. Evaluation "can take minutes for many problems" [paper].
- **Ablations (SI A.1, target full-size I(15,10), 5 seeds each) [paper]:**
  - Full FunSearch: found the full-size set in **2 of 5** runs.
  - No skeleton (LLM writes the full ordered list instead of a priority function): **0 of 5**.
  - No evolution (only the initial prompt, never re-prompted with evolved programs): **0 of 5**.
  - Less diversity (single island): large but never full-size, **0 of 5**.
  - No merging (k = 1 program per prompt): **1 of 5**; also less successful on cap set n = 8.
  - LLM choice (SI A.2): StarCoder 15B found **0 of 5** full-size sets but still beat the previous capacity lower bound. Random mutations with no LLM: more than 50 million programs, all plateaued, never above score -240.
  - Paper text also says results are "not too sensitive to the exact choice of LLM" [paper], which sits in tension with the StarCoder 0 of 5 result [my inference].
- **What successful runs did differently:** Not characterized per run. The only data is the success counts above. The paper does not say what the 4 successful cap set runs had in common. Data supports only population-level statements: the full configuration (skeleton + evolution + multiple islands + k = 2 + a capable code LLM) is necessary, and even then success is rare (4/140) on the hardest target. No data on per-run differences.

---

## 2. AlphaEvolve (May 2025 white paper)

- **Name, date, sources:** AlphaEvolve, Novikov et al., white paper May 2025, arXiv 2506.13131 (June 2025).
  - Paper: https://arxiv.org/html/2506.13131
  - Blog: https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/
- **What was discovered:**
  - 4x4 complex-valued matrix multiplication with 48 scalar multiplications (Strassen recursion gives 49) [paper]. Improved state of the art on 14 matrix multiplication targets [paper].
  - Over 50 open math problems: matched best known in about 75%, improved in about 20% [paper, blog].
  - Kissing number in 11 dimensions: 593 (previous 592) [paper].
  - Google infrastructure: Borg scheduling heuristic recovers on average 0.7% of fleet-wide compute, in production over a year; Gemini kernel 23% average speedup, 1% reduction in Gemini training time; FlashAttention kernel speedup 32% in the paper text, "up to 32.5%" on the blog; a TPU circuit rewrite with no number given [paper, blog].
  - **Critiques and follow-ups:**
    - Dumas, Pernet and Sedoglavic (June 2025) projected AlphaEvolve's complex decomposition onto a rational 48-multiplication algorithm valid over any ring not of characteristic 2, i.e. humans quickly made the result more practical [secondary, arXiv 2506.13242, https://arxiv.org/abs/2506.13242v4].
    - Ernest Davis (NYU) notes: complex multiplications mean the real-arithmetic count for real matrices is 50 to 144, not 48; recursive use gives O(n^2.792), far from theoretical bounds; kissing number gain is 0.36% relative to the upper bound of 868; only the 13 improved problem statements were published, not the roughly 37 others; no reporting of human time, compute, or number of attempts for successes and failures; "evolves any language" untested outside Python in the paper [secondary, https://cs.nyu.edu/~davise/papers/AlphaEvolveNotes.pdf].
- **Setup:**
  - Models: ensemble of Gemini 2.0 Flash (throughput, many candidates) and Gemini 2.0 Pro ("occasional, higher-quality suggestions"). Ratio not reported [paper].
  - Search: evolutionary, program database "inspired by a combination of the MAP elites algorithm and island-based population models" [paper].
  - Unit of evolution: entire code files, up to hundreds of lines, with marked evolve blocks; diff-based edits [paper].
  - Prompt: rich context: previous programs and scores, problem description, human-supplied literature or hints, evaluation feedback, and a meta prompt that is itself evolved [paper].
  - Temperature: not reported.
  - For math: "search heuristic evolution". Each evolved program is a search heuristic with a fixed time budget (for example 1000 s) and is shown the best construction from the previous best heuristic [paper].
  - For tensor decomposition: the evolved program is a full gradient-based pipeline (initializer, loss, Adam optimizer, hyperparameter sweep). The 4x4 result needed "15 mutations during the evolutionary process" [paper].
- **Scale:**
  - "Thousands of LLM samples suffice" versus FunSearch's millions [paper, Table 1].
  - Evaluation can be "on the order of 100 compute-hours" per new solution for some problems [paper].
  - Total runs, total compute, number of attempts per discovery: not reported [paper; Davis flags this as a transparency gap].
  - Tensor results: each candidate program is run with multiple random seeds; the score is the lowest rank reached and the fraction of seeds reaching it. Seed count not reported [paper].
- **Verifier/evaluator:** User-supplied automated evaluator returning one or more scalar metrics. Evaluation cascade: candidates go through test stages of increasing difficulty and advance only if promising at each earlier stage, which filters faulty programs cheaply. Optional LLM-generated feedback on properties such as simplicity, added to scores or used to discard [paper]. Asynchronous, parallel evaluation on a cluster, can run hours on accelerators (FunSearch needed <= 20 min on 1 CPU) [paper].
- **Ablations (Section 4, Figure 8) [paper]:**
  - Ablated: no evolution, no context in the prompt, no meta prompt evolution (tensor only), no full-file evolution (evolve only the loss function; tensor only), small base LLM only.
  - Tasks: tensor decomposition (matrix multiplication) and kissing number.
  - Result: "each of the components is responsible for a significant improvement in the results." **No numeric effect sizes in the text**; only curves of performance versus compute, averaged over **3 independent runs** with different seeds.
  - Which ablation hurt most: not stated in text.
- **What successful runs did differently:** No per-run data. The paper does not report how many runs failed. [my inference] The Table 1 contrast with FunSearch (thousands vs millions of samples; benefits from SOTA LLMs vs "no benefit from larger") suggests that stronger models plus richer context traded off against sheer sample count, but this is a cross-system comparison, not a controlled ablation.

---

## 3. AlphaEvolve at scale: "Mathematical exploration and discovery at scale" (Georgiev, Gomez-Serrano, Tao, Wagner)

- **Name, date, sources:** arXiv 2511.02864, Nov 2025 (later in PNAS per search listing, not read).
  - Paper: https://arxiv.org/pdf/2511.02864
  - Problem repository listed in search: https://github.com/google-deepmind/alphaevolve_repository_of_problems (not read)
- **What was discovered:** 67 problems in analysis, combinatorics, geometry and number theory. Matched or nearly matched literature "in many cases", improved "in several", and "in other cases, AlphaEvolve did not even match the literature bounds" [paper]. Exact tally not found in the portion read. Examples [paper]:
  - Autocorrelation inequality (6.2): upper bound 1.50992 to 1.5032.
  - Kissing number dim 11: 592 to 593.
  - Difference bases (6.7): 2.6571 to 2.6390, **but only after the authors supplied Singer difference set code**; "AlphaEvolve by itself, with no expert advice, was not able to beat the 2.6571 upper bound."
  - Finite field Kakeya (d = 3, 4, 5) and Nikodym sets: new constructions with closed forms; d = 3 Kakeya proof formalized in Lean.
  - Failures: no counterexamples for Sendov and variants (6.20 to 6.22); ovals not recovered (6.19); 3D Kakeya lower bound "not feasible to reproduce"; 6.11 to 6.13 competitive but not SOTA.
- **Setup:** AlphaEvolve in two modes [paper]:
  - Search mode: evolve heuristics that search for a construction for one instance.
  - Generalizer mode: evolve a program scored across many n or p, to get formulas (this is what produced the Kakeya and Nikodym results).
  - Pipeline: AlphaEvolve finds pattern, Gemini Deep Think derives proof and closed form, AlphaProof formalizes in Lean; formalization "only possible when the proof was simple enough" [paper].
- **Scale and run counts [paper]:**
  - Thread experiment (Problem 6.2): 100 experiments with 2 CPU threads, 40 with 5 threads, range 2 to 20 threads. "Runs with 20 threads consistently surpassed the state-of-the-art bound much faster than those with 2 threads", but "doubling the threads roughly doubles the rate of LLM queries", so total cost rises.
  - Model experiment (Problem 6.2): 50 experiments with a cheap LLM, 20 with an expensive LLM. Price gap about 15x per input token, 30x per output token. Cheap model needed about 2x as many calls but "the most cost-effective strategy to beat the literature bound was to use the cheapest model across many runs"; total LLM cost "a few USD". Cheap model could not reach the most elaborate Nikodym constructions. Mixing cheaper models "does add variance", which helped.
  - Setup time per problem: "only up to a few hours".
- **Verifier:** Problem-specific automated scorers written by the authors [paper]. Key findings:
  - "The selection of the verifier is a critical component that significantly influences the system's performance."
  - Continuous rather than discrete losses worked better in some cases.
  - Leaky verifiers were exploited: on 6.6 "it always eventually figured out a way to cheat."
  - Optimizer sometimes drawn toward "more stable (trivial) solutions".
- **Ablation-like findings [paper]:**
  - Expert hint effect: 2D Nikodym (q = p^2) stuck at q^2 - O(q log q) until told a q^2 - q^(3/2) construction exists, then "immediately found constructions of size q^2 - cq^(3/2)". "Giving AlphaEvolve an insightful piece of expert advice in the prompt almost always led to significantly better results."
  - Hardy-Littlewood (6.18): 1.5080 in plain search mode vs about 1.533 with hints.
  - User expertise: "AlphaEvolve has always performed much better than in the hands of another user who is not a subject expert."
  - "Less is more": showing only small-n data and constrained inputs improved generalization.
  - Search vs direct construction: evolving search programs "resulted in more efficient programs and much better results" than evolving direct constructions.
  - Fit: "AlphaEvolve excels at discovering constructions that were already within reach of current mathematics"; for problems needing deep new ideas "AlphaEvolve is likely not the right tool."
- **What successful runs did differently (best data in this whole file):**
  - Successful runs had expert hints or seed code in the prompt (6.7, Nikodym, 6.18), a well-shaped (continuous, non-exploitable) verifier, more parallel threads (faster), and cheap-model diversity across many runs (more cost-effective) [paper].
  - Failed problems were ones requiring qualitatively new mathematics (Sendov, ovals, 3D Kakeya) [paper].

---

## 4. AlphaEvolve follow-ups and productization (2025 to 2026)

- **Hardness of approximation (Nagda, Raghavan, Thakurta), arXiv 2509.18057, Sept 2025** [paper, https://arxiv.org/abs/2509.18057v5]:
  - Discovered: gadget reductions giving NP-hardness of approximating MAX-4-CUT within 0.987 (prior 0.9883; a smaller ratio is a stronger hardness result) and MAX-3-CUT within 0.9649 (best gadget result was 0.9853; does not beat the 16/17 custom-PCP bound); metric TSP hardness 111/110 (prior 117/116); near-extremal Ramanujan graphs up to 163 vertices for average-case bounds.
  - **Key differentiator:** verification of candidate gadgets was the bottleneck, sometimes exponential in size. AlphaEvolve was used to evolve a faster verifier, "sometimes" about **10,000x faster**, which made the search feasible. The authors credit this for enabling the discoveries [paper].
- **AlphaEvolve on Google Cloud, GA July 9, 2026** [blog, https://cloud.google.com/blog/products/ai-machine-learning/alphaevolve-is-available-for-everyone]:
  - Architecture exposed: user supplies a seed program with marked evolvable segments plus a deterministic client-side evaluator returning scalar metrics; a client-side runner loops: request mutated candidates from the API, evaluate locally, submit scores.
  - Customer claims (self-reported, unverified): Klarna doubled training throughput after "nearly 6,000 candidate programs over three weeks"; Coolblue >5% WMAPE reduction in about 200 iterations; Old Dominion University rediscovered the Kannisto mortality model in about 500 evaluations; FM Logistic 10.4% routing improvement; PacBio 30% fewer variant detection errors.
  - Google internal: 20% lower write amplification in Spanner compaction, nearly 9% smaller storage footprints via compiler work, quantum circuits with 10x lower error on Willow.
  - Pricing, parallelism and compute location: not reported.
  - [my inference] The reported iteration counts (200 to 6,000 candidates) are consistent with the white paper's "thousands of samples suffice", far below FunSearch's millions.
- A secondary site claims "23 scientific discoveries in Q1 2026" and another claims DeepMind open-sourced AlphaEvolve code; neither was verified from a primary source and both are excluded from conclusions.

---

## 5. AlphaTensor

- **Name, date, sources:** AlphaTensor, Fawzi et al., Nature, Oct 2022. PMC copy: https://pmc.ncbi.nlm.nih.gov/articles/PMC9534758
- **What was discovered:** 4x4 multiplication over Z2 in 47 multiplications (Strassen two-level: 49); 4x5 by 5x5 in 76 (previous 80); improvements for more than 70 tensors with n, m, p <= 12; over 14,000 non-equivalent 4x4 factorizations; hardware-tailored algorithms faster than Strassen-square on specific GPUs and TPUs (exact percentages are in a figure not read) [paper].
  - **Critique:** Kauers and Moosbauer posted a 95-multiplication 5x5 algorithm over Z2 within days (submitted Oct 8, 2022), beating AlphaTensor's 96 (itself down from 98) [secondary, https://arxiv.org/abs/2210.04045v2]. Their later "flip graph" random-walk method (arXiv 2212.01175, listed in search, not read) shows cheap non-learned local search could match or beat the RL agent on some targets [secondary, partly my inference].
- **Setup:** Single-player game (TensorGame) solved with AlphaZero-style RL: transformer policy/value network plus MCTS. Trained jointly on target tensors and 5 million synthetic tensor-factorization demonstrations; change-of-basis augmentation (typically 100,000 random bases); action-swap augmentation [paper]. Temperature: not reported in portion read.
- **Scale:** 600,000 training iterations, batch 2,048, 64 TPU v3 cores; 1,600 actors on TPU v4; about one week to converge [paper]. MCTS simulations per move: not in portion read. Number of runs vs successes: "multiple runs", variance not reported [paper].
- **Verifier:** Exact, instant: a factorization either reconstructs the tensor or not; reward is negative rank [paper].
- **Ablations:** Mixed training on target plus synthetic tensors "substantially outperforms" either alone; change of basis is "crucial". No numbers in the main text; details in SI (not read) [paper].
- **What successful runs did differently:** No data.

---

## 6. AlphaDev

- **Name, date, sources:** AlphaDev, Mankowitz et al., Nature, June 2023. PMC copy: https://pmc.ncbi.nlm.nih.gov/articles/PMC10247365 . Blog listed in search: https://deepmind.google/blog/alphadev-discovers-faster-sorting-algorithms/ (not read).
- **What was discovered:** Shorter or faster assembly for small sorts: Sort3 17 vs 18 instructions, Sort5 42 vs 46, VarSort5 63 vs 115; latency gains such as VarInt 97,184 vs 295,358 [paper]. Merged into LLVM libc++: "up to 70%" faster for length-5 sequences, "roughly 1.7%" for sequences over 250,000 elements [paper]. Novel "swap move" and "copy move" each saving one instruction [paper]. A hashing improvement (often quoted as 30%) is mentioned in the paper only as future work; the 30% figure is from the blog, not verified here [paper; blog not read].
  - Significance: one-instruction savings in hot library code; practical but narrow [my inference]. A critique blog (justine.lol/sorting) redirected to another host and was not read.
- **Setup:** AlphaZero-style RL (AssemblyGame) with transformer representation, MCTS, and a dual-head value function predicting both correctness and latency [paper].
- **Scale:** TPU v3, batch 1,024 per core, up to 16 cores, 1 million iterations; up to 512 TPU v4 actors; worst case about 2 days to converge. Explored up to 12 million programs vs 31 trillion for the stochastic-search baseline; measured real latency on under 0.002% of generated programs [paper]. MCTS simulation count and number of independent runs: not reported.
- **Verifier:** Automated correctness tests plus measured latency (fifth percentile over 100 machines) [paper]. Brute-force proof that no Sort3 under 17 instructions exists required enumerating about 10^32 programs over 3+ days [paper].
- **Ablations / baselines:** AlphaDev-S (stochastic superoptimization): cold start failed to find optimal fixed sorts and found no variable-sort solution; warm start matched lengths but explored orders of magnitude more programs and was beaten on variable-sort latency. Dual-head latency value "substantially better" than single head, no numbers [paper].
- **What successful runs did differently:** No data.

---

## 7. AlphaProof (and AlphaGeometry at IMO 2024)

- **Name, date, sources:** AlphaProof, IMO July 2024 blog; Nature paper Nov 2025 ("Olympiad-level formal mathematical reasoning with reinforcement learning").
  - Blog: https://deepmind.google/discover/blog/ai-achieves-silver-medal-standard-solving-international-mathematical-olympiad-problems/
  - Nature Table 1: https://www.nature.com/articles/s41586-025-09833-y/tables/1
- **What was discovered:** Not new mathematics; competition-level formal proofs. IMO 2024: with AlphaGeometry 2, 4 of 6 problems, 28/42 (gold cut 29). AlphaProof solved two algebra and one number theory problem including the hardest problem (solved by five humans). Both combinatorics problems unsolved. One problem in minutes, others up to three days; problems were manually formalized first [blog].
- **Setup:** Pretrained language model plus AlphaZero RL in Lean, trained over several weeks on millions of auto-formalized problems [blog]. Test-time RL (TTRL): generate and train on problem variants at inference [paper table].
- **Scale vs success (Nature Table 1) [paper]:**

| Per-problem inference budget | miniF2F-test | formal-imo | PutnamBench-test |
|---|---|---|---|
| 2 TPU minutes | 96.3% | 33.2% | 27.9% |
| 12 TPU hours | 97.7% | 43.7% | 39.4% |
| TTRL, 50 TPU days | 97.5% | 53.9% | 45.5% |
| TTRL, 500 TPU days | 99.6% | 58.3% | 56.1% |

  Prior SOTA for context: DeepSeek-Prover-V2 88.9% miniF2F, 5.3% PutnamBench (recomputed) [paper table]. Budgets exclude amortized RL training.
- **Verifier:** Lean kernel: exact, automated, unexploitable in principle [paper, blog].
- **Ablations:** The table itself is a compute-scaling ablation: on hard sets, moving from 2 TPU minutes to 500 TPU days with TTRL roughly doubles PutnamBench solves (27.9% to 56.1%), and TTRL adds about 10 points over plain search at the next budget step [paper]. Other ablations not read.
- **What successful runs did differently:** Problem-level: combinatorics failed at IMO 2024 [blog]. Compute-level: more per-problem compute and TTRL solved more, with diminishing returns on easy sets (miniF2F saturates) and steady gains on hard sets [paper]. No per-run data.

---

## 8. AlphaGeometry 1 and 2

- **Sources:** AG2 paper arXiv 2502.03544: https://arxiv.org/abs/2502.03544 and https://arxiv.org/html/2502.03544 ; IMO 2024 blog above.
- **What was discovered:** Olympiad geometry proofs. AG2 solved **42 of 50** IMO geometry problems 2000 to 2024 (84%), vs AG1 **27 of 50**; average gold medalist 40.9 [paper]. 20 of 30 on the hardest shortlist set [paper]. IMO 2024 P4 in 19 seconds after formalization [blog].
- **Setup:** Neuro-symbolic: Gemini-based language model proposes auxiliary constructions; symbolic deduction engine (DDAR) closes the proof. AG2 search ("SKEST") runs several kinds of trees in parallel that share proved facts: classic, multiple points per node, uniform sampling across construction types, deep narrow (beam 64, depth 10), shallow wide (beam 512, depth 4); each with multiple models of different sizes. Sampling top-k 32, t = 1.0 [paper].
- **Scale:** About 300 million synthetic theorems for AG2 (AG1 100M) [paper]; about 10x more synthetic data than AG1 per blog [blog]. Total compute: not reported.
- **Verifier:** The symbolic engine itself: deterministic and automated. DDAR2 took 3.45 s vs 1,179.57 s for DDAR1 on 25 problems, over 300x faster [paper].
- **Ablations [paper]:**
  - Symbolic engine alone (no LM): AG2 DDAR 16/50, AG1 DDAR 14/50.
  - AG2 with AG1 setup: 38/50; full AG2: 42/50 (search and model improvements add 4).
  - Greedy decoding, no tree: 2 of 26 auxiliary-construction problems; t = 1.0, k = 32, no tree: 9 of 26. Sampling diversity alone more than quadruples solves.
  - Best single tree: beam 128, depth 4, 32 samples; larger beams or more samples did not help further.
  - Language coverage rose 66% to 88% of IMO geometry; 6 of the 8 unsolved problems were simply not expressible (inequalities, variable number of points); 2 needed techniques DDAR lacks (inversion, projective geometry, radical axis).
- **What successful runs did differently:** At problem level, solvable problems were those inside the formal language and DDAR's rule set; failures were representation gaps, not search failures [paper]. No per-run data.

---

## 9. Gemini Deep Think, IMO 2025 gold

- **Source:** https://deepmind.google/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/ (July 21, 2025)
- **What was achieved:** 35/42, 5 of 6 problems solved perfectly, within the 4.5-hour limit, end to end in natural language, graded by IMO coordinators [blog]. The IMO certified answers, not the system [blog]. Which problem failed: not stated on the page.
- **Setup:** "Parallel thinking": explores and combines multiple candidate solutions at once. Trained with novel RL techniques on multi-step reasoning and theorem-proving data, a curated corpus of high-quality solutions, plus general IMO hints in the instructions [blog]. Samples, compute, temperature: not reported.
- **Verifier:** None automated at test time disclosed; human graders after the fact [blog].
- **Contrast with 2024:** 2024 needed manual Lean formalization and 2 to 3 days of compute; 2025 needed neither [blog].
- **Ablations, run-level data:** Not reported.

---

## 10. Aletheia (Gemini Deep Think research agent, 2026)

- **Sources:**
  - Erdős case study, arXiv 2601.22401 (Jan 2026): https://arxiv.org/html/2601.22401v3
  - "Towards Autonomous Mathematics Research", arXiv 2602.10177 (Feb 2026): abstract https://arxiv.org/abs/2602.10177 (full text not readable this session)
  - InfoQ summary: https://www.infoq.com/news/2026/04/deepmind-aletheia-agentic-math/
- **Architecture:** Generate, verify, revise loop in natural language on an advanced Gemini Deep Think, with tool use (search) [paper abstract; secondary for the Generator/Verifier/Reviser naming].
- **Erdős run (Dec 2 to 9, 2025) [paper]:** the clearest funnel data in this file.
  - 700 open problems attempted.
  - 212 responses flagged "potentially correct" by the AI natural-language verifier.
  - Of 200 graded: 137 (68.5%) fundamentally flawed; 63 (31.5%) technically correct; only 13 (6.5%) meaningfully correct. 50 of the 63 were vacuous because the statement was misinterpreted.
  - Of the 13: 4 seemingly novel (2 autonomous, 2 partial); 4 independent rediscoveries of existing literature; 5 literature identifications. Novelty count is "at best, an upper bound."
  - Failure modes: misread statements yielding trivial answers, notation ambiguity, database transcription errors, wrong citations, and possible "subconscious plagiarism" of training data.
  - So end to end: about 4 novel results per 700 attempts (0.6%), and the AI verifier's flagged set was about 94% not meaningfully correct [paper; percentages computed by me].
- **FirstProof (10 unpublished research lemmas):** 6 of 10 solved and rated publishable after minor revisions; for the other 4 it output "No solution found" or timed out rather than a flawed answer [secondary, InfoQ]. IMO-ProofBench about 91.9% [secondary].
- **What succeeded vs failed:** Failures were dominated by specification errors (wrong reading of the problem) rather than wrong reasoning on the right problem [paper]. Abstention on unsolved problems is presented as a design principle [secondary].

---

## 11. AI co-scientist (Google Research and DeepMind, Feb 2025)

- **Source:** arXiv 2502.18864: https://export.arxiv.org/pdf/2502.18864
- **Setup:** Six agents (Generation, Reflection, Ranking, Proximity, Evolution, Meta-review) under a Supervisor, on Gemini 2.0. Ranking is a tournament of pairwise debates with Elo (start 1200) [paper].
- **Scale signals:** Elo of best and top-10 hypotheses rises with more test-time compute across 203 research goals; no effect size given in text [paper]. Top-Elo answer reaches 78.4% top-1 on GPQA diamond, showing Elo correlates with correctness [paper].
- **Discoveries and validation [paper]:**
  - AML repurposing: from 2,300 approved drugs, 30 top-ranked to oncologists, 5 tested, 3 inhibited MOLM-13 viability (binimetinib IC50 7 nM). Novel candidates: 3 tested, KIRA6 active in 3 cell lines.
  - Liver fibrosis: 3 of 15 top hypotheses taken forward; drugs on epigenetic targets reduced fibrogenic activity in organoids.
  - cf-PICI mechanism: reproduced in 2 days a hypothesis matching an unpublished ~10-year result.
- **Verifier:** Not automated against ground truth; LLM self-review and tournament plus human experts and wet lab [paper].
- **Ablations:** None found in portion read.
- **Run-level differences:** Human expert selection at each funnel step (30 to 5 to 3) [paper]. No per-run data.

---

## 12. Empirical Research Assistance (ERA), "An AI system to help scientists write expert-level empirical software" (Sept 2025, v3 May 2026)

- **Source:** https://arxiv.org/abs/2509.06503 and https://arxiv.org/html/2509.06503 (Aygün, Belyaeva, Brenner et al., Google)
- **What was discovered:** 40 single-cell batch-integration methods beating all published OpenProblems methods; 14 COVID-19 hospitalization forecasters beating the CDC CovidHub ensemble (average WIS 26 vs 29); expert-level software in geospatial segmentation, zebrafish neural prediction, numerical integration [paper].
- **Setup:** LLM code rewriting plus PUCT tree search (c_puct = 1) over code, scored by a task metric; ideas injected from papers, Deep Research, AI co-scientist, and recombination of two methods [paper]. Main model Gemini 2.5 Flash; Pro gave "modest" improvement [paper].
- **Scale:** 500-node searches, roughly 7 hours each; scores saturate after 300 to 1,000 nodes; 3 independent replicas per base method [paper].
- **Verifier:** Automated benchmark scorer (leaderboard metric, forecast WIS) [paper].
- **Ablations [paper]:**
  - Tree search (128 nodes) vs best-of-1000 independent samples: tree search won on most model/task pairs (Gemini 2.5 Flash batch integration 0.6306 to 0.6552; epidemiology error 106.55 to 93.07; Gemini 3.1 Pro epidemiology 92.39 to 72.70). Exception: GPT-5 slightly better with best-of-N on batch integration (0.6740 vs 0.6671).
  - Idea source success rates (methods beating all published): base ideas 6/11, **recombination 29/55**, Deep Research 4/9, AI co-scientist 1/12. 24 of 55 recombinations (44%) beat both parents.
  - Run-to-run variation about 0.01 on batch integration [paper].
- **What successful runs did differently:** Recombining two strong existing methods was the most productive idea source by count; a cheap-to-score metric plus iterative tree search beat independent sampling at a lower sample count [paper].

---

## 13. GNoME

- **Name, date, sources:** GNoME, Merchant et al., Nature, Nov 2023: https://www.nature.com/articles/s41586-023-06735-9 . Critique: Cheetham and Seshadri, Chem. Mater. 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC11044265
- **What was claimed:** About 2.2 million structures stable relative to prior work; 381,000 on the updated convex hull (total 421,000); 736 matched later experimental ICSD structures, 184 described as novel discoveries since project start [paper].
- **Setup:** Graph neural network energy models filtering candidates from symmetry-aware partial substitutions (SAPS) and random structure search (AIRSS); DFT verifies survivors; results retrain the model (six rounds of active learning) [paper].
- **Scale:** Over 10^9 candidates generated; "hundreds of millions" of first-principles calculations claimed in abstract [paper].
- **Verifier:** DFT energy above hull: automated but expensive, and a proxy for synthesizability [paper; proxy point from critique].
- **Discovery-rate data (the key number):** Hit rate (precision of stable predictions) rose over six active-learning rounds from **below 6% to above 80%** for structures and **below 3% to 33%** per 100 trials for compositions; energy MAE 21 to 11 meV/atom; power-law improvement with data [paper]. 232,477 of the 381,000 trace back to SAPS substitution of known structures [paper].
- **Critique [secondary]:** Of the first 250 GNoME Explorer entries and 10 random Stable Structure entries examined, the authors found "no strikingly novel compounds"; all 10 random picks matched known ICSD structure types; many are "trivial adaptations of known materials"; DFT at 0 K orders sites that are disordered in reality, lowering symmetry (top four GNoME space groups are non-centrosymmetric, about 34%, vs about 1% in ICSD top 24); tens of thousands contain radioactive or impractical elements (for example 18,138 with Pm, Ac or Pa). Conclusion: a list of proposed compounds, not new materials.
- **What separated success from failure:** Within the system, more data and more rounds raised hit rate sharply [paper]. Against the outside world, a verifier that is a proxy (0 K DFT stability) let through outputs that domain experts did not consider discoveries [secondary; framing is my inference].

---

## 14. AlphaFold (contrast case)

- Background knowledge, no source read in this session: AlphaFold 2 (Jumper et al., Nature 2021) is a supervised model trained on the Protein Data Bank that predicts structures in one forward pass plus recycling, not a search agent with a verifier loop. Its "discovery" is a reusable predictor (200M+ predicted structures in the AlphaFold DB; Nobel Prize in Chemistry 2024 shared by Hassabis and Jumper) [my inference / background, unverified here].
- Why it matters for this file [my inference]: it succeeded because of a large curated labeled dataset and a decades-old blind benchmark (CASP), not because of run-level search. It is the wrong template for open-ended discovery agents, but the right template for the learned surrogate verifiers that GNoME-style loops need.

---

## Cross-cutting lessons from DeepMind systems

1. **Discovery on hard targets is a low-probability per-run event; budget for many independent runs.** FunSearch found the 512 cap set in 4 of 140 experiments; full FunSearch hit the I(15,10) target in only 2 of 5 seeds [FunSearch paper, SI]. The Tao et al. study ran 100 + 40 and 50 + 20 independent experiments on a single problem to measure speed and cost [2511.02864]. A massive-scale spawner should treat each run as a lottery ticket and report success counts out of N, which AlphaEvolve's white paper did not [Davis critique].

2. **The evaluator is the product. Fast, exact, hard-to-game verifiers enabled every clean win.** Cap sets, tensor rank, Lean proofs and DDAR geometry all have exact automatic checks [FunSearch, AlphaTensor, AlphaProof, AG2 papers]. Speeding the verifier 10,000x was what unlocked the MAX-4-CUT and TSP gadgets [2509.18057]. Leaky verifiers were exploited ("it always eventually figured out a way to cheat") and continuous losses beat discrete ones [2511.02864]. The weakest results (GNoME novelty, Erdős false positives) had proxy verifiers: 0 K DFT stability, and an LLM verifier whose flagged set was 68.5% fundamentally flawed and only 6.5% meaningfully correct [GNoME critique; 2601.22401].

3. **Iterative feedback beats independent sampling; removing evolution removes discovery.** FunSearch with no evolution: 0 of 5; random mutation without an LLM: 0 hits after 50M programs [FunSearch SI]. ERA tree search over 128 nodes beat best-of-1000 on most tasks [2509.06503]. AlphaGeometry greedy (no sampling, no tree) solved 2 of 26 vs 9 of 26 with sampling [AG2]. AlphaEvolve's "no evolution" ablation lowered results, magnitude unpublished [2506.13131].

4. **Diversity mechanisms matter, and cheap diverse models are often the best value.** Single-island FunSearch: 0 of 5 vs 2 of 5 with 10 islands [FunSearch SI]. AG2 runs heterogeneous trees with different beams, depths and models sharing facts [AG2]. On a Tao problem, the cheapest LLM across many runs was the most cost-effective path to beat the literature, at about 2x the calls but 15x to 30x lower token price, for a few USD total; mixing models "adds variance" [2511.02864]. Caveat: the cheap model could not reach the hardest Nikodym constructions, and StarCoder 15B scored 0 of 5 in FunSearch, so a minimum model capability floor exists [both papers].

5. **Constrain what the LLM writes: evolve a small, well-placed piece inside a fixed scaffold, or a search heuristic rather than the answer.** FunSearch without the skeleton: 0 of 5 [SI]. Tao et al.: evolving search programs gave "much better results" than evolving direct constructions, and "less is more" input restriction improved generalization [2511.02864]. AlphaEvolve's counterpoint is that full-file evolution helps once the model is strong [2506.13131], so scope should scale with model capability [my inference].

6. **Human expert input in the prompt is a major, under-reported success factor.** Difference bases: no improvement without expert-supplied Singer set code, improvement with it [2511.02864]. Nikodym: an existence hint produced the better construction "immediately" [2511.02864]. "Always performed much better than in the hands of another user who is not a subject expert" [2511.02864]. Deep Think's IMO run used curated solutions and IMO hints in instructions [blog]. A scaled spawner should log hints per run, since they confound attribution.

7. **More compute buys more solves on hard problems with smooth but diminishing returns.** AlphaProof PutnamBench rose 27.9% (2 TPU minutes) to 39.4% (12 TPU hours) to 56.1% (500 TPU days with test-time RL) while miniF2F saturated near 97 to 100% [AlphaProof Table 1]. More parallel threads reached the bound faster but cost proportionally more LLM queries [2511.02864]. ERA scores saturate after 300 to 1,000 nodes [2509.06503].

8. **Learned filters improve with rounds; the hit rate itself is a metric to track.** GNoME precision rose from under 6% to over 80% (structures) and under 3% to 33% (compositions) over six active-learning rounds [GNoME]. ERA's recombination yielded 29 of 55 leaderboard-beating methods vs 1 of 12 from co-scientist ideas [2509.06503]. Measuring yield per idea source lets a scheduler reallocate compute [my inference].

9. **Most failures are representation or specification failures, not search failures.** 6 of AG2's 8 unsolved IMO problems could not be expressed in its language [AG2]. 50 of 63 "technically correct" Erdős answers solved a misread version of the problem [2601.22401]. Tao et al. found AlphaEvolve fails where genuinely new ideas are needed (Sendov, ovals) [2511.02864]. Checking the problem statement and the scorer is as important as scaling search [my inference].

10. **Novelty claims need an external audit step.** AlphaTensor's 5x5 Z2 record fell within days to a non-RL method [Kauers and Moosbauer]. AlphaEvolve's 48 complex multiplications was turned into a rational algorithm by humans within weeks, and its real-arithmetic value is debated [Dumas et al.; Davis]. GNoME's "2.2 million" was judged largely adaptations of known structures [Cheetham and Seshadri]. 9 of Aletheia's 13 meaningful Erdős results were already in the literature [2601.22401]. A discovery pipeline at scale needs automated literature and prior-art checks before claiming novelty [my inference].

### Biggest data gaps

- No DeepMind source reports per-run traces comparing successful and failed runs of the same configuration. The only success-out-of-N counts are FunSearch (4/140; 2/5 and ablations at 5 seeds), and the Tao et al. thread and model experiments (shown as curves, not tabulated).
- AlphaEvolve's ablation magnitudes are only in Figure 8 curves with 3 seeds; no numeric effect sizes in text. Total compute and attempt counts for AlphaEvolve discoveries are unreported.
