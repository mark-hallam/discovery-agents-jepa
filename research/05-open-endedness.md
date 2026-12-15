# 05. Open-endedness, quality-diversity and evolutionary search: how search finds rare breakthroughs

Research worker report. Compiled 2026-12-13.

Evidence labels:
- [paper] the claim and numbers come from the primary paper (abstract, HTML or PDF) that I read.
- [secondary] from a blog post, project page or third-party summary that I read.
- [my inference] my own interpretation or extrapolation; not directly shown by a source.

Caveat on method: most sources were read through an automated page reader that sometimes truncates long papers. Where a number lives only in a figure I could not see, I say so rather than guess. Classical island-model and restart literature (pre-LLM) was not fetched in this pass; where I mention it, it is labelled background or inference.

---

## 1. The core thesis: objectives deceive, stepping stones matter

### 1.1 Novelty search (Lehman and Stanley, "Abandoning Objectives", Evolutionary Computation 2011)

Source: https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf [paper]

Claim: objective functions are deceptive. Local optima and dead ends pull search away from the goal, so rewarding progress toward the goal can prevent reaching it. Novelty search ignores the objective and rewards behavioural difference instead, which preserves stepping stones that objective search discards.

Numbers [paper]:

| Domain | Novelty search | Objective (fitness) NEAT | Random selection |
|---|---|---|---|
| Hard maze, runs solved | 39/40 (mean 35,109 evals) | 3/40 | 4/40 |
| Hard maze, archive capped at 250 | 40/40 (mean 38,324 evals) | | |
| Medium maze, evals to solve | 18,274 | 56,334 (about 3x slower, p < 0.001) | 21/40 solved |
| Unenclosed maze, runs solved | 5/100 | 2/100 (not significant) | |
| Biped walking, mean distance | 4.04 m (best 13.7 m) | 2.88 m (best 6.8 m), p < 0.01 | |

Mechanism [paper]: novelty = mean distance to k = 15 nearest neighbours in behaviour space (current population plus a permanent archive of individuals whose novelty passed a threshold).

Important limit [paper]: novelty search is not universally better. In the unenclosed maze, where the behaviour space is too unconstrained, it barely beats objective search (5/100 vs 2/100). Pure novelty needs a behaviour space where "interesting" and "different" are correlated.

Note on the capped archive [paper]: capping the archive at population size (250) did not hurt (40/40). The archive does not need to be infinite to work, which matters for engineering at scale.

### 1.2 Picbreeder and the cost of a priori objectives (Woolley and Stanley, GECCO 2011)

Source: https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p957.pdf [paper]

Claim: images discovered by open-ended, objective-free human selection in Picbreeder could mostly not be re-discovered when used as explicit targets by the same algorithm (NEAT plus CPPNs).

Numbers [paper], 20 runs each, 30,000-generation cap:
- Simple: 14/20 succeeded (solutions about 3x larger than original).
- Crescent: 11/20.
- Eye: 1/20, at generation 4,840, versus 12 generations originally in Picbreeder.
- Warp, Butterfly, Skull: 0/20.
- The Skull was originally found in 74 cumulative generations with a population of 15, from ancestors resembling a crescent, a donut and a dish, none of which look like a skull.

Why it matters [paper]: objective search rewards resemblance to the target and therefore penalises the stepping stones that do not resemble it. This is the empirical core of "Why Greatness Cannot Be Planned": ambitious targets are often reached only via intermediates that no objective would have rewarded.

[my inference] For a discovery swarm, the 74-generation vs 0/20 contrast is the single most persuasive data point: the same representation and the same variation operator succeed or fail depending purely on whether selection is objective-driven or interestingness-driven.

---

## 2. Quality-diversity: illuminate the space, keep an archive of elites

### 2.1 MAP-Elites (Mouret and Clune 2015)

Source: https://arxiv.org/abs/1504.04909 [paper, abstract only]

Claim: instead of returning one best solution, keep a grid (map) over user-chosen dimensions of variation (behaviour descriptors) and store the best solution found in each cell. This "illuminates" how performance varies across the space, and because it explores more broadly it tends to find a better overall best than single-objective search. Demonstrated on modular neural networks and simulated and real soft robots.

Numbers: none in the abstract; I did not read the full paper's figures. [paper]

### 2.2 Go-Explore (Ecoffet et al.; Nature 2021 "First return, then explore")

Sources: https://arxiv.org/abs/2004.12919 [paper, abstract], https://ar5iv.labs.arxiv.org/html/1901.10995 [paper, 2019 preprint full text]

Claim: exploration fails through two pathologies.
- Detachment: the agent forgets how to reach promising frontier states it once visited.
- Derailment: the agent fails to return to a promising state before exploring from it.
The fix is an explicit archive of stepping-stone states ("cells"), then: pick a cell, return to it (deterministically restore it), then explore from it.

Numbers (2019 preprint) [paper]:
- Montezuma's Revenge without domain knowledge: robustified mean 43,763; Phase 1 mean 57,439. Prior state of the art about 11,500 (max 17,500). Human expert mean 34,900.
- Montezuma's Revenge with domain knowledge in the cell representation: robustified mean 666,474; best single run 18,003,200 (1,441 levels). Human world record 1,219,200.
- Pitfall with domain knowledge: mean 59,494, max 107,363; the paper says first algorithm to score above zero. Without domain knowledge: 22 rooms found, no reward.
- Nature 2021 version [paper, abstract]: solves all previously unsolved Atari games and surpasses the state of the art on all hard-exploration games.

[my inference] The jump from 43,763 to 666,474 with a better cell representation shows that the behaviour descriptor (how you bin "where you are") is the dominant design decision. A bad descriptor caps an archive method.

---

## 3. Co-evolving problems and solutions, and models of interestingness

### 3.1 POET and Enhanced POET (Wang, Lehman, Clune, Stanley)

Source: https://eng.uber.com/enhanced-poet-machine-learning [secondary, official Uber AI blog]; paper at https://arxiv.org/pdf/2003.08536 (not read in full)

Claims [secondary]:
- POET generates environments and optimises agents in them together, with transfer (goal switching): if an agent from another environment beats the incumbent, it replaces it.
- Environments that POET solves are "almost always" failed by evolution strategies run directly on them, even with a hand-designed linear curriculum. They are solved only inside the open-ended process.
- Original POET's ANNECS (accumulated number of novel environments created and solved) plateaus after about 20,000 iterations because its environment encoding is a small fixed parameter set. Enhanced POET, with CPPN-encoded terrain and the PATA-EC novelty measure (environment novelty judged by how it ranks the current agents), keeps ANNECS rising for the whole run.

[my inference] Two lessons: (1) transfer between niches is how stepping stones found for one problem unlock another; (2) open-endedness is capped by the expressiveness of the problem generator. A fixed problem space plateaus.

### 3.2 OMNI-EPIC (Faldor, Zhang, Cully, Clune; ICLR 2025)

Source: https://arxiv.org/html/2405.15568v3 [paper]

Mechanism [paper]:
- A foundation model proposes the next task in natural language and writes it as code (environment plus reward plus a separate success detector).
- Context: sample a random archive task, retrieve the most similar archived tasks (both successes and failures) by embedding.
- A second "model of interestingness" (MoI) compares the new task to its nearest archived neighbours and rejects it unless it is novel, surprising, diverse and worthwhile.
- Success detector agreed with humans 72.7% of the time in a 50-person study.

Ablations [paper]: both "without task archive" and "without model of interestingness (learning progress only)" perform significantly worse on cell coverage (diversity) and on ANNECS-OMNI (progress), p < 0.05. Exact values are in figures I could not read.

### 3.3 Open-endedness is essential for ASI (Hughes et al., ICML 2024 position)

Source: https://arxiv.org/html/2406.04268v1 [paper]

Definition [paper]: a system is open-ended with respect to an observer if its artefacts are both novel (the observer's model keeps being surprised) and learnable (more history makes the future more predictable). Interestingness is encoded in the observer's loss.

Claims [paper]: current foundation models are not open-ended to an observer who can model their training data; scaling passive training alone is unlikely to get there. Foundation models are useful as mutation operators and as models of human interestingness. Safety risks listed: specification gaming, artefacts too complex for oversight, drift into useless regions, societal feedback loops, emergent interactions.

### 3.4 AI-generating algorithms (Clune 2019)

Source: https://arxiv.org/abs/1905.10985 [paper, abstract]

Three pillars: meta-learn architectures, meta-learn learning algorithms, generate effective learning environments. [my inference] A discovery swarm that evolves its own agent designs (ADAS, DGM) and its own problem sets (POET, OMNI-EPIC) is an instance of pillars 1 and 3.

---

## 4. LLM-driven evolution

### 4.1 ELM, Evolution through Large Models (Lehman et al. 2022)

Source: https://arxiv.org/abs/2206.08896v1 [paper, abstract]

Claims: code LLMs trained on edit histories make far better mutation operators than random genetic programming mutation. ELM plus MAP-Elites in Sodarace produced hundreds of thousands of functional walker programs in a domain the LLM had never seen, and these were used to train a new conditional model. [paper] [my inference] This is the first demonstration of "search generates data the model lacked", the bootstrapping loop a discovery swarm wants.

### 4.2 Promptbreeder (Fernando et al., ICML 2024)

Source: https://ar5iv.labs.arxiv.org/html/2309.16797 [paper]

- GSM8K zero-shot 83.9% vs OPRO 80.2%, APE 77.9%, PS+ 60.5% (PaLM 2-L). [paper]
- Population of 50 units, 20 to 30 generations, binary tournament. Each unit has task-prompts plus a mutation-prompt that itself evolves (self-referential). [paper]
- Share of offspring beating parent on GSM8K by operator: zero-order hyper-mutation 42%, lineage-based 26%, first-order hyper-mutation 23%, EDA rank-and-index 12.7%, direct 12%, EDA 10.7%, Lamarckian 6.3%. [paper]
- Ablation: removing any self-referential operator hurt in nearly all cases (Appendix L numbers not visible to me). [paper]
- Diversity tools used: drop prompts with BERT cosine similarity above 0.95; 10% crossover; when search stalls, prepend random strings, apply fitness sharing on embedding similarity and mutate sampling temperature. [paper]

[my inference] The operator table matters: operators that inject fresh, less-conditioned content (zero-order hyper-mutation) beat narrow local edits by about 3x to 6x in improvement rate.

### 4.3 EvoPrompt (Guo et al., ICLR 2024)

Source: https://arxiv.org/abs/2309.08532 [paper, abstract]

LLM-implemented evolutionary operators over a prompt population beat human-engineered prompts on 31 datasets, by up to 25% on BIG-Bench Hard.

### 4.4 QDAIF, Quality-Diversity through AI Feedback (Bradley et al., ICLR 2024)

Source: https://ar5iv.labs.arxiv.org/html/2310.13032 [paper]

- LLM both mutates text and judges quality and the diversity descriptor (for example genre, sentiment). MAP-Elites archive over those AI-judged descriptors. [paper]
- Human evaluation averaged across three domains: QDAIF human QD score 0.772, Fixed-Few-Shot 0.767, Shuffling 0.696, LMX Quality-Only 0.650, Random 0.606. Human-AI agreement 0.833 for QDAIF. [paper]
- Poetry (GPT-4, 200 iterations): QD score QDAIF 130 vs Fixed Seed Rewrite 99 vs Random 76. [paper]
- Key ablation: quality-only search (same LLM mutation, no diversity archive) "does not significantly outperform" fixed prompting and is often weaker; authors conclude single-objective optimisation cannot guide search for diverse high-quality text alone. [paper]
- AI diversity labels agreed with humans 73% on average, 95% for non-neutral labels. [paper]

### 4.5 ADAS, Automated Design of Agentic Systems (Hu, Lu, Clune; ICLR 2025)

Source: https://arxiv.org/pdf/2408.08435 [paper]

- Meta Agent Search: a meta-agent writes new agents in code, conditioned on an ever-growing archive of prior discoveries. [paper]
- Gains over hand-designed agents: DROP F1 +13.6 points; MGSM +14.4%; transferred to GSM8K +25.9% and GSM-Hard +13.2%. [paper]

Counter-evidence: "Inefficiencies of Meta Agents for Agent Design" (2025), https://arxiv.org/html/2510.06711v1 [paper]
- Feeding the meta-agent the whole archive (ADAS-style cumulative context) did not help: best-agent training scores 55.0 cumulative vs 60.0 parallel (no history) vs 60.3 evolutionary (condition on top parents). [paper]
- Cumulative context gave the most behaviourally diverse agents; evolutionary curation the least. Parallel curation had highest coverage: 95.9% of questions answered by at least one of 90 agents. [paper]
- Cost: design cost only broke even at about 15,000 deployed examples, and only for DROP and MMLU with parallel curation; elsewhere never. [paper]

[my inference] An archive helps when it is used to choose parents and stepping stones, not when it is dumped wholesale into the prompt. Raw context length is not a substitute for selection.

### 4.6 Darwin Gödel Machine (Zhang, Hu, Lu, Lange, Clune; ICLR 2026)

Source: https://arxiv.org/html/2505.22954v3 [paper]

- Coding agent rewrites its own code; every working child is kept in an open-ended archive; parents are sampled roughly proportional to score and inversely proportional to number of children, with every agent keeping non-zero probability. 80 iterations. [paper]
- SWE-bench 20.0% to 50.0%; Polyglot 14.2% to 30.7% (full benchmark). [paper]

The cleanest archive ablation in the LLM literature [paper]:

| Variant | SWE-bench | Polyglot (subset) |
|---|---|---|
| DGM full (archive + self-improve) | 50.0% | 38.0% |
| DGM greedy (archive kept, always pick top agent) | 39.7% | 30.0% |
| DGM without self-improve (fixed meta-agent) | 39.0% | 28.0% |
| DGM without open-ended exploration (no archive, always modify latest) | 23.0% | 14.0% |

- Removing the archive collapses gains almost entirely (50.0 to 23.0, from a 20.0 start). Greedy selection from the archive loses about 10 points. [paper]
- Transfer: evolved agent with Claude 3.7 Sonnet 19.0% to 59.5% on SWE-bench; o3-mini 23.0% to 33.0%; cross-benchmark transfer 14.2% to 28.9% on Polyglot. [paper]
- Cost: about 2 weeks per SWE-bench run and "significant API costs". [paper]

Follow-up re-analysis: "Does Failure Feedback Direct Agent Self-Modification?" (2026), https://arxiv.org/pdf/2610.14662 [paper]
- In DGM logs (145 modifications), the specific failure shown to the agent was repaired 8.3% of the time vs 11.6% for the parent's other failures: no detectable directed repair. [paper]
- Simulations of zero-mean random variation plus selection reproduce the best scores reached. Mean score change per edit: +1.1 (DGM), -0.7 (fixed editor), +0.1 (no archive). [paper]
- DGM's edge over the fixed editor is linked to viability: self-editing produced working agents 49% vs 33% (SWE-bench), 75% vs 23% (Polyglot). [paper]

[my inference] This is a sobering and useful result: a large share of the gain may come from selection over a diverse archive of viable variants, not from the LLM "reasoning about its failures". Engineering effort should go into cheap viable variation plus good selection, and gains should be reported separately as target repair, transfer and held-out net change, as the authors recommend.

### 4.7 AlphaEvolve / FunSearch (brief; covered in depth by another worker)

Source: https://graphcore-research.github.io/alpha-eval [secondary summary of the AlphaEvolve paper]

Ablations (qualitative, numbers only in a figure) [secondary]: removing the evolutionary loop (just re-prompting from the initial program) significantly degrades performance; removing rich prompt context, removing meta-prompt evolution, restricting to single-function edits and using only small LLMs each hurt.

### 4.8 OpenEvolve (open-source AlphaEvolve reimplementation)

Source: https://huggingface.co/blog/codelion/openevolve [secondary, author's blog]

- Circle packing (26 circles): 2.634 vs AlphaEvolve 2.635. Progress 1.87 initial, 2.18 at gen 10, 2.32 at gen 100, then 2.634. [secondary]
- Lessons [secondary]: a two-phase run (broad exploration, then a larger population with more islands, 4 then 5, and a revised system prompt) was "crucial for breaking through plateaus"; low latency matters because many generations are needed; model diversity helps; a fast model for most generations plus occasional strong-model calls worked best.

### 4.9 ShinkaEvolve (Sakana AI; ICLR 2026)

Sources: https://arxiv.org/html/2509.19349v1 [paper], https://sakana.ai/shinka-evolve/ [secondary]

- Matched or beat AlphaEvolve's 26-circle packing result (about 2.63598) in under 150 program evaluations, versus thousands typical for prior systems. [paper]
- Three innovations [paper]: (1) parent sampling weighting a sigmoid fitness term by a novelty term favouring programs with fewer offspring; (2) novelty rejection sampling: reject candidates whose code embedding has cosine similarity above 0.95 to the archive, with an optional LLM judge for borderline cases; (3) UCB1 bandit choosing among LLMs by recent fitness gains.
- Islands: 2 to 4 islands; occasional migration; each island's best program is never migrated, to protect its uniqueness. [paper]
- Ablations (qualitative only in the text I read) [paper]:
  - Weighted (fitness plus novelty) parent sampling beat both hill climbing and random. Hill climbing started strong but plateaued early.
  - Embedding-based novelty rejection gave substantial gains over none; adding an LLM novelty judge gave only marginal extra gain.
  - Bandit LLM ensemble beat a fixed ensemble, which beat a single LLM only moderately.
- Other results [secondary]: evolved MoE load-balancing loss with -5.81% inefficient routing and +1.73% average across seven benchmarks; ALE-Bench average +2.3%, one task from 5th to 2nd place.

### 4.10 CodeEvolve (EMNLP Findings 2026)

Sources: https://arxiv.org/html/2510.14150 [paper], https://aclanthology.org/2026.findings-emnlp.1345.pdf [paper]

- Island GA with per-island CVT-MAP-Elites archive, inspiration-based multi-parent crossover, meta-prompting, depth exploitation and a plateau scheduler that raises exploration when progress stalls. [paper]
- Matches or beats AlphaEvolve on 5 of 9 instances; beats OpenEvolve and ShinkaEvolve on 6 of 9 under matched conditions with open-weight Qwen3-Coder-30B; about $6 vs about $35 for a Gemini ensemble on 26-circle packing. [paper]
- Ablations [paper]:
  - Only the full method surpasses AlphaEvolve on 32-circle packing (2.93956 vs 2.93794). On 26 circles, the naive baseline needs more than twice as many evaluations.
  - MAP-Elites "clearly necessary for surpassing AlphaEvolve's results" on n = 32; CVT variant best.
  - Island topology: only the Cycle (ring) topology surpassed AlphaEvolve. Complete (all-to-all) topology was only slightly better than no migration; authors note excessive migration reduces diversity.
  - Inspiration-only (no ancestor depth) beats AlphaEvolve; depth-only does not.
  - Exploration improved 42 to 59% of candidates from the weakest parent quartile; exploitation improved only 12 to 14% of candidates from the fittest quartile. [paper]

[my inference] The parent-quartile result is striking: mutating weak but different parents produced improvements far more often than polishing the champion. This is the stepping-stone thesis measured inside an LLM evolutionary system.

### 4.11 LEVI (2026)

Source: https://arxiv.org/html/2605.09764v1 [paper]

- Claim: stronger search architecture can substitute for larger LLMs. CVT-MAP-Elites with bootstrapped seeding; a router sends most mutations to a small model and reserves a large model for periodic "paradigm shifts". [paper]
- Ablations (3 seeds) [paper]: removing bootstrapped diverse seeds caused the largest drop (Spot Scheduling 50.2 to 42.3; Transaction Scheduling 68.3 to 62.8). Weaker diversity dimensions dropped Spot Scheduling 50.2 to 45.2. Removing the large model hurt on EPLB (63.9 to 57.2) but slightly helped on Transaction Scheduling.
- Cost: $4.50 per run vs $15 to $30 for frontier-model baselines (3.3 to 6.7x cheaper). [paper]

### 4.12 Diversity collapse in LLM evolution (2026)

- VendiEvolve, https://genaicreativity.org/icml2026/files/40/40_paper.pdf [paper, workshop]: argues pairwise novelty checks and islands do not stop the search frontier collapsing onto one "semantic template"; in ShinkaEvolve circle-packing runs the best lineage committed to a row-grid layout by generation 5 and archive Vendi score plateaued near 1.91 over about 100 programs. VendiEvolve 2.608 vs ShinkaEvolve 2.556 cumulative best (single seed, so weak evidence).
- EvoDiverse, "Towards Diverse Scientific Hypothesis Search with LLMs" (ICML 2026), https://arxiv.org/html/2606.10587v1 [paper]: strong selection pressure causes premature convergence. Parallel tempering (cold and hot pools with Metropolis-Hastings swaps, and a novelty-seeking prompt in the hot pool) gave: JNK3 top-10 AUC 0.63 vs MOLLEO 0.58; GSK3B 0.76 vs 0.70; about 90 diverse molecular candidates vs about 50; circle packing diversity 0.78 and best 2.5461 vs plain EA 0.61 / 2.4986 vs frequent-migration islands 0.48 / 2.4247. Frequent-migration islands had the worst diversity.

---

## 5. Population structure, migration, restarts, archive vs greedy: cross-cutting evidence

| Design choice | Evidence | Direction |
|---|---|---|
| Archive vs greedy / latest-only | DGM: 50.0 (archive) vs 39.7 (greedy top-1) vs 23.0 (no archive) on SWE-bench [paper] | Archive with non-greedy sampling wins by large margin |
| Novelty vs objective selection | Hard maze 39/40 vs 3/40 [paper]; Picbreeder targets 0/20 for skull [paper] | Objective-only fails on deceptive problems |
| Fitness plus novelty parent sampling | ShinkaEvolve: beats hill climbing (which plateaus early) and random [paper] | Mix exploitation with an offspring-count novelty bonus |
| Novelty rejection of near-duplicates | ShinkaEvolve: substantial gain from embedding filter at 0.95 cosine [paper]; Promptbreeder uses same 0.95 filter [paper] | Cheap embedding dedup is high value; LLM judge adds little |
| Island migration topology | CodeEvolve: ring beats all-to-all; all-to-all barely beats none [paper]; EvoDiverse: frequent migration lowest diversity [paper] | Sparse, structured migration; protect each island's best |
| Behaviour descriptor quality | Go-Explore 43,763 vs 666,474 with better cell representation [paper]; LEVI weaker diversity dims 50.2 to 45.2 [paper] | Descriptor choice is a first-order lever |
| Diverse seeding | LEVI: removing bootstrapped seeds is the largest drop [paper] | Start wide |
| Whole-archive-in-prompt | Meta-agent inefficiencies: 55.0 cumulative vs 60.3 evolutionary [paper] | Selection beats context stuffing |
| Exploring from weak parents | CodeEvolve: 42 to 59% improvement rate from weakest quartile vs 12 to 14% from fittest [paper] | Stepping stones are often low-fitness |
| Restarts and phase changes | OpenEvolve two-phase run broke plateaus [secondary]; CodeEvolve plateau scheduler [paper]; Promptbreeder stall interventions [paper] | Detect stagnation, then inject exploration |
| Model ensemble / routing | ShinkaEvolve bandit > fixed ensemble > single model [paper]; LEVI small model plus occasional large model at 3 to 7x lower cost [paper] | Many cheap mutations, rare expensive ones |
| Directed repair vs selection | DGM re-analysis: no detectable directed repair; selection over random variation suffices to reproduce trajectories [paper] | Invest in viability and selection, not only in clever reflection |

Background, not fetched in this pass [my inference, from general knowledge of the evolutionary computation literature]: classical island-model GAs and restart strategies (for example CMA-ES with increasing-population restarts) are long-established ways to avoid premature convergence. The 2025 to 2026 LLM papers above re-confirm the same principles at the level of program and prompt search.

---

## 6. AI-generated research ideas: diversity and interestingness judgement

### 6.1 Can LLMs generate novel research ideas? (Si, Yang, Hashimoto; ICLR 2025)

Source: https://ar5iv.labs.arxiv.org/html/2409.04109 [paper]

- 104 participants (49 idea writers, 79 reviewers), 298 reviews. [paper]
- AI ideas judged more novel than expert human ideas: 5.64 vs 4.84 (p < 0.01); feasibility slightly lower, not significant. [paper]
- Diversity collapse: of 4,000 generated seed ideas only about 200 (about 5%) were non-duplicates, and unique ideas plateaued as generation continued. [paper]
- LLM judges unreliable: best LLM reviewer agreed with humans 53.3% vs 56.1% human-human; others 43.3 to 51.7%. Authors conclude LLMs "cannot currently serve as reliable evaluators". [paper]

### 6.2 Interestingness judged by LLMs, other evidence

- QDAIF: AI-judged diversity labels agree with humans about 73% on average, 95% on non-neutral labels; human-AI agreement on QDAIF outputs 0.833. [paper] (https://ar5iv.labs.arxiv.org/html/2310.13032)
- OMNI-EPIC: removing the model of interestingness significantly worsens both diversity and progress. [paper] (https://arxiv.org/html/2405.15568v3)
- ShinkaEvolve: LLM novelty judge adds only marginal benefit over an embedding filter. [paper]

[my inference] LLMs are decent at relative, local judgements ("is this different from its 5 nearest neighbours? which axis is it on?") and poor at absolute quality judgements of research ideas. Use them as filters and descriptors, not as final arbiters of value. Ground truth must come from execution, verification or humans.

---

## 7. Implications for a discovery swarm: testable design rules

Each rule states the evidence it rests on and a test that would confirm or refute it in our system.

1. **Keep an archive of all viable discoveries; never run greedy-only.** Sample parents by a mix of score and an inverse-offspring-count novelty bonus, with non-zero probability for every member. Evidence: DGM 50.0 vs 39.7 (greedy) vs 23.0 (no archive); ShinkaEvolve hill climbing plateaus. Test: A/B a greedy top-k scheduler against archive sampling on a fixed budget; expect the archive arm to win on final best and on number of distinct high-scoring families.

2. **Deduplicate before you evaluate.** Reject candidates whose embedding cosine similarity to the archive exceeds about 0.95 before spending evaluation budget. Evidence: ShinkaEvolve substantial gain; Promptbreeder uses the same filter; 95% duplication of raw LLM research ideas. Test: log the rejection rate and compare best-found per evaluation dollar with and without the filter.

3. **Invest heavily in the behaviour descriptor (what makes two discoveries "different").** Define diversity axes per domain (mechanism class, method family, data source, assumption set) and bin the archive on them (MAP-Elites or CVT-MAP-Elites). Evidence: Go-Explore 43,763 vs 666,474 from the cell representation; LEVI weaker dimensions 50.2 to 45.2; CodeEvolve MAP-Elites needed to pass AlphaEvolve. Test: run two descriptor sets on the same problem and compare coverage and best score.

4. **Run multiple islands with sparse ring migration and protected champions.** Each island explores semi-independently; migrate rarely, in a ring, never move an island's best. Evidence: CodeEvolve ring > all-to-all approx none; EvoDiverse frequent-migration islands had lowest diversity; ShinkaEvolve champion protection. Test: vary migration interval and topology; measure archive diversity (for example Vendi score) and best score over time.

5. **Give weak-but-different parents real budget.** Reserve a fixed share (for example 30 to 50%) of mutations for low-fitness, high-novelty parents. Evidence: CodeEvolve 42 to 59% improvement rate from the weakest quartile vs 12 to 14% from the fittest; Picbreeder skull stepping stones. Test: track improvement rate by parent fitness quartile in our own logs.

6. **Use a hot and a cold pool, and swap between them.** One pool with strong selection (exploit), one with tolerant selection and novelty-seeking prompts (explore), exchanging members by a principled rule. Evidence: EvoDiverse gains in diversity and best score over plain EA and islands. Test: compare against a single pool at equal budget on diversity and top-k quality.

7. **Detect stagnation and change phase automatically.** When the best score or archive diversity has not improved for N generations, raise exploration: new seeds, hotter sampling, new prompt framings, a stronger model, or a restart of the stalled island from archive stepping stones. Evidence: OpenEvolve two-phase plateau break; CodeEvolve plateau scheduler; Promptbreeder stall interventions. Test: measure time-to-next-improvement after a stall with and without the scheduler.

8. **Route most mutations to cheap fast models; call the strongest model rarely and on purpose.** Use a bandit over models scored by recent improvement. Evidence: ShinkaEvolve bandit > fixed ensemble > single model; LEVI 3.3 to 6.7x cheaper; OpenEvolve "speed matters". Test: cost per improvement under a bandit vs a single frontier model.

9. **Seed wide.** Start from many deliberately different seeds (different method families, different framings), not one baseline. Evidence: LEVI's largest ablation drop was removing bootstrapped seeds. Test: compare one-seed vs multi-seed starts on final archive coverage.

10. **Select from the archive; do not stuff it into context.** Give each agent its parent plus a few curated inspirations (top performers and random diverse members), not the full history. Evidence: meta-agent study 55.0 cumulative vs 60.3 evolutionary; CodeEvolve inspiration-only beats depth-only. Test: vary context curation strategy at fixed token budget.

11. **Co-evolve the problems, not only the solutions.** Let the swarm propose new sub-questions and benchmarks, filtered by a model of interestingness against nearest archived neighbours, and allow solutions to transfer across problems. Evidence: POET environments unsolvable by direct optimisation or curricula; OMNI-EPIC archive and MoI ablations both significant; DGM cross-benchmark transfer. Test: track ANNECS-style "novel problems created and solved" over time; a flat curve means the generator is too narrow.

12. **Use LLMs as local novelty and descriptor judges, never as final value judges; verify by execution or humans.** Evidence: LLM idea reviewers agree with humans 53% vs 56% human-human; QDAIF diversity labels about 73 to 95% agreement; DGM re-analysis shows gains are reproducible by selection on verified scores. Also report target repair, transfer and held-out net change separately. Test: periodically audit a random sample of archive entries with human or execution-based verification and measure judge agreement.

---

## Sources actually read

- https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf
- https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p957.pdf
- https://arxiv.org/abs/1504.04909
- https://arxiv.org/abs/2004.12919
- https://ar5iv.labs.arxiv.org/html/1901.10995
- https://eng.uber.com/enhanced-poet-machine-learning
- https://arxiv.org/html/2405.15568v3
- https://arxiv.org/html/2406.04268v1
- https://arxiv.org/abs/1905.10985
- https://arxiv.org/abs/2206.08896v1
- https://ar5iv.labs.arxiv.org/html/2309.16797
- https://arxiv.org/abs/2309.08532
- https://arxiv.org/abs/2310.13032v4 and https://ar5iv.labs.arxiv.org/html/2310.13032
- https://arxiv.org/abs/2408.08435 and https://arxiv.org/pdf/2408.08435
- https://arxiv.org/html/2510.06711v1
- https://arxiv.org/html/2505.22954v3
- https://arxiv.org/pdf/2610.14662
- https://graphcore-research.github.io/alpha-eval
- https://huggingface.co/blog/codelion/openevolve
- https://arxiv.org/html/2509.19349v1 and https://sakana.ai/shinka-evolve/
- https://arxiv.org/html/2510.14150 and https://aclanthology.org/2026.findings-emnlp.1345.pdf
- https://arxiv.org/html/2605.09764v1
- https://genaicreativity.org/icml2026/files/40/40_paper.pdf
- https://arxiv.org/html/2606.10587v1
- https://ar5iv.labs.arxiv.org/html/2409.04109

## Gaps for a follow-up pass

- Exact numbers for MAP-Elites (full paper), Enhanced POET ANNECS values, OMNI-EPIC ablation values, ShinkaEvolve ablation curves and Promptbreeder Appendix L were in figures or truncated sections I could not read.
- Classical island-model and restart literature (pre-LLM) not fetched; worth one targeted pass.
- Huxley-Gödel Machine and other 2026 DGM successors not covered.
