# What makes discovery agents different

Dec 13, 2026 · @Mark

## Summary

The 1-in-1,000 breakthrough run is not a different kind of agent. It is a lucky draw from a distribution that the system design sets. Across every documented case, discovery comes from raising the per-run success rate p, running enough independent attempts N to collect the rare hit, and having a verifier that can tell the hit apart from the noise.

No published study compares the trace of a winning run against losing runs of the same configuration. Nobody has yet answered "what did the lucky run do differently" at the level of individual decisions. What the evidence does show is which design variables move p, and by how much. Those are the levers you can reproduce:

1. **A cheap, exact, hard-to-game verifier.** Every durable discovery had one (Lean proof checker, executed score, physical test). Without one, most output is wrong: 68.5% of Gemini's graded Erdos answers were fundamentally flawed, and A-Lab's automated claims shrank from 41 new compounds to 3 correct syntheses, none new.
2. **Many independent attempts, sized to the rarity of success.** Per-attempt success on hard open problems runs about 1% to 9%. FunSearch found its cap set record in 4 of 140 full experiments. Seeing a 1-in-1,000 event with 95% confidence takes about 3,000 attempts.
3. **Feedback loops with an archive of stepping stones, not one-shot sampling.** FunSearch without evolution solved 0 of 5 runs, against 2 of 5 with it. The Darwin Goedel Machine scored 50.0% with its archive, 39.7% with greedy selection and 23.0% without exploration.
4. **Engineered diversity.** One island instead of ten took FunSearch from 2 of 5 to 0 of 5. Only about 5% of 4,000 LLM research ideas were non-duplicates, and RL-tuned models lose to their base models at large sample counts.
5. **A model above the capability floor.** Weaker models solved 0 of 9 problems in DeepMind's AlphaProof Nexus test even with 100 attempts and 24 hours; the strong model solved all 9 with a basic loop. Scaffolding then buys efficiency, about 2x to 5x on the hardest problems.
6. **The right problems.** The wins cluster in neglected long-tail problems ("open through obscurity rather than difficulty") and in constructions or counterexamples that are cheap to check.
7. **A constrained search space.** Evolving a small function inside a fixed skeleton, or a search program rather than the answer, beat free-form generation (FunSearch without the skeleton: 0 of 5).
8. **Persistence with state kept outside the context window**, such as a plan file or a shared world model, over runs of hours rather than minutes.
9. **Expert hints at the decisive moment.** A one-line hint unlocked the Nikodym set construction in the Tao and DeepMind AlphaEvolve study "immediately".
10. **Guards against false discovery**: a separate prior-art check (9 of Gemini's 13 meaningful Erdos results were already known), a statement-fidelity check, and protection against reward hacking.

The practical answer to "how do we reproduce them" is therefore: pick problems with exact verifiers, raise p with the levers above, spend N on diverse attempts, and log every run so that, for the first time, winning and losing traces can be compared directly. The companion doc, Discovery swarm blueprint, turns this into a build plan.

## Case files

Twenty-two documented cases show the same pattern: the clean wins had exact verifiers and many attempts, and the collapses had proxy verifiers. Full records with every number and its source are in the research notes folder (discovery-agents/research, files 01 to 09).

| Case | What it found | Scale and hit rate | Verifier | What made the difference |
| --- | --- | --- | --- | --- |
| [FunSearch](https://pmc.ncbi.nlm.nih.gov/articles/PMC10794145) (DeepMind, 2023) | Largest known cap set in dimension 8 (size 512); better bin packing | Cap set record in 4 of 140 experiments; about 1 million samples per run | Executed program scored exactly | Ablations at 5 seeds: full 2/5; no evolution, no skeleton, one island, or a smaller model each 0/5 |
| [AlphaEvolve white paper](https://arxiv.org/abs/2506.13131) (DeepMind, 2025) | 4x4 complex matrix multiply in 48 multiplications; 0.7% of Google fleet compute recovered | "Thousands" of samples, not millions; attempts per result not reported | Cascade of automated evaluators | Evolution, rich context, meta-prompt evolution and full-file edits each mattered (curves only, 3 seeds) |
| [AlphaEvolve maths study](https://arxiv.org/abs/2511.02864) (Tao, Georgiev, Gomez-Serrano, Wagner, 2025) | 67 problems; about 75% matched the best known result, about 20% improved | Many runs per problem; the cheapest model cost "a few USD" | Exact scorers, hardened after exploits | Expert hints decisive; evolving search programs beat evolving answers; leaky scorers were gamed |
| [Gemini Erdos sweep](https://arxiv.org/abs/2601.22401) (DeepMind, Dec 2025) | 13 meaningful results on 700 open Erdos problems, 4 genuinely new | 212 flagged, 200 graded, 68.5% fundamentally flawed | LLM verifier, then human experts | 50 of 63 "technically correct" answers solved a misread problem; most real wins were obscure, not hard |
| [AlphaProof Nexus](https://arxiv.org/pdf/2605.22763v1) (DeepMind, May 2026) | 9 of 353 formal Erdos problems, 44 of 492 OEIS conjectures | Up to 3,000 episodes per problem, a few hundred dollars per solve | Lean | Weaker models 0 of 9 even at 100 attempts; strong model solved all 9 with a basic loop; full agent 2x to 5x cheaper on the hardest |
| [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y/tables/1) (DeepMind) | IMO 2024 silver; PutnamBench results | PutnamBench 27.9% at 2 TPU minutes, 56.1% at 500 TPU days | Lean | Test-time RL on problem variants; steady gains with compute |
| [AlphaGeometry 2](https://arxiv.org/abs/2502.03544) (DeepMind) | 42 of 50 IMO geometry problems | Greedy decoding 2 of 26 construction problems, sampling 9 of 26 | Symbolic engine | Sampling diversity; 6 of 8 failures could not be expressed in its language |
| [GNoME](https://www.nature.com/articles/s41586-023-06735-9) (DeepMind, 2023) | 2.2 million predicted stable crystals | Hit rate rose from under 6% to over 80% over six rounds | Zero-kelvin DFT stability, a proxy | Critics found "no strikingly novel compounds" in their sample: the proxy verifier capped novelty |
| [Darwin Goedel Machine](https://arxiv.org/html/2505.22954v3) (Sakana and UBC, 2025) | Self-improving coding agent | SWE-bench 20.0% to 50.0% | Benchmark harness | Archive 50.0%, greedy parent 39.7%, no exploration 23.0%; a 2026 log study found selection over random variation is sufficient to explain the gains |
| [ShinkaEvolve](https://sakana.ai/shinka-evolve/) (Sakana, 2025) | Matched AlphaEvolve on 26-circle packing | About 150 evaluations | Exact geometry score | Novelty-weighted parent sampling, embedding dedup, a bandit over models |
| [CodeEvolve](https://arxiv.org/html/2510.14150) (2026) | Matched or beat AlphaEvolve on 5 of 9 problems | About $6 against $35 | Exact scores | Islands with ring migration; children of weak parents improved 42% to 59% of the time, of the fittest 12% to 14% |
| [AI co-scientist](https://export.arxiv.org/pdf/2502.18864) (Google, 2025) | Leukaemia drug repurposing, liver fibrosis targets, a bacterial gene-transfer mechanism | 2,300 drugs screened, 30 to experts, 8 tested, about 5 active | Tournament of LLM debates, then wet lab | Elo rose with test-time compute; experts chose what to test |
| [Kosmos](https://arxiv.org/html/2511.02824v2) (FutureHouse and Edison, 2025) | 7 reported discoveries, 3 reproductions, 4 novel, none wet-lab validated | 12-hour runs, about 200 rollouts, $200 a run | Structured world model, human review | 85.5% accuracy on data analysis but 57.9% on interpretation |
| [Robin](https://arxiv.org/html/2505.13400) (FutureHouse, 2025) | Ripasudil for dry macular degeneration | 30 ranked candidates, top 5 picked by humans | LLM judge, then lab assay | Its agent reported a 7.5-fold effect where humans measured 1.75-fold on the same data |
| [AI Scientist](https://sakana.ai/ai-scientist-first-publication/) (Sakana, 2024 to 2025) | One workshop paper accepted | 42% of experiments never ran; its novelty check passed all 12 ideas | LLM reviewer | Execution, not ideation, was the binding constraint |
| [A-Lab](https://pmc.ncbi.nlm.nih.gov/articles/PMC10700133/) (Berkeley, 2023) | Claimed 41 new compounds | Critique: 3 of 58 targets made correctly, none new; Nature corrected the paper in Jan 2026 | Automated X-ray analysis | A fallible automated verifier produced confident false discoveries |
| [Knuth, Claude's Cycles](https://cs.stanford.edu/~knuth/papers/claude-cycles.pdf) (2026) | Open TAOCP cycle construction for odd m | 31 Python explorations in about an hour | Executable check | A plan file updated after every run; the human restarted it and kept it on track |
| [Unit distance disproof](https://openai.com/index/model-disproves-discrete-geometry-conjecture/) (OpenAI, May 2026) | Disproved Erdos's planar unit distance conjecture | Reportedly succeeded in about half of maximum-budget runs (secondary) | External mathematicians | A tool from algebraic number theory applied to discrete geometry |
| [Agentic Group Evolution](https://arxiv.org/abs/2612.00750) (Dec 2026) | Solved an open problem listed at SODA 2026 | One 15.6-hour run, ten agents, about $4,465 | Lean plus unanimous blind peer review | Beat a lead-plus-workers team and best-of-10 single agents; 87% of merged results revised after review |
| [ART enzyme system](https://www.anthropic.com/research/claude-discovers-novel-enzyme-system) (Anthropic, Sep 2026) | A phage reverse transcriptase system with repeat arrays | 949 agent sessions, 21.5 hours, 215.6 million tokens; 200,000 candidates to 20 | Human scientists at the bench | Trivially parallel decomposition plus a ruthless pre-filter; function still unknown |
| [GPT-Rosalind brain atlas](https://openai.com/index/scaling-ai-research-for-complex-biological-data/) (OpenAI, Oct 2026) | Untested leads on brain gene perturbations | Thousands of agents, one per perturbation, 32 minutes | Blinded experts | Same model and compute; splitting the work beat one agent, preferred 75% of the time |
| [Navier-Stokes blowup](https://openai.com/index/navier-stokes-solution/) (OpenAI, Sep 2026) | Claimed finite-time blowup for the forced problem | About 10,000 agents, 88 hours, about 130 billion output tokens | Lean | Clay calls it "apparently" settled and is reviewing; a preprint argues the Lean and written proofs differ |

## The underlying science

Why the same model on the same problem usually fails and occasionally succeeds is well explained: on a hard problem each attempt has a small, problem-specific chance of success, and those chances are spread very unevenly across problems. Everything below either raises that chance, buys more attempts, or picks the right answer out of the pile.

### Repeated sampling and the selection bottleneck

- **Coverage keeps rising with attempts.** In [Large Language Monkeys](https://arxiv.org/abs/2407.21787), DeepSeek-Coder-V2 went from 15.9% of SWE-bench Lite with one attempt to 56% with 250, above the 43% single-attempt record at the time. Coverage follows roughly c = exp(a k^b) in the number of attempts k.
- **Picking the winner is the bottleneck.** On MATH, Llama-3-8B had a correct answer somewhere in its pool 98.4% of the time at 10,000 samples, but majority vote and reward models moved only from 40.5% to 41.4%. Selection plateaus at a few hundred samples.
- **Why the curve looks like a power law.** [Schaeffer et al. 2025](https://arxiv.org/abs/2502.17578) show failure falls exponentially per problem, and the heavy spread of difficulty across problems turns that into a power law overall.
- **Leaky verifiers cap useful breadth.** With imperfect unit tests the best number of samples is often under 10 ([2411.17501](https://arxiv.org/abs/2411.17501)), because false positives grow with every attempt.

### Test-time compute

- [Snell et al. 2024](https://arxiv.org/abs/2408.03314): adapting compute to each prompt is over 4x more efficient than best-of-N, and a small model can beat one 14x larger, but only where the small model already succeeds sometimes.
- AlphaProof on PutnamBench rose from 27.9% at 2 TPU minutes to 56.1% at 500 TPU days. Returns are steady but diminishing.
- Parallel paths usually beat one long chain at equal budget (ParaThinker: +12.3% at 1.5B parameters, +7.5% at 7B), and longer reasoning can lower accuracy on some tasks.

### Tuning narrows exploration

- [Yue et al. 2025](https://arxiv.org/abs/2504.13837): RL-tuned models win at one attempt, but base models win at tens to hundreds of attempts. On Minerva at k=128 the 32B base model leads by about 9 points. The RL model solved nothing the base model could not.
- Prolonged RL with resets (NVIDIA ProRL) can widen what a model solves, mostly where the base is weak, so this is a measurable trade-off rather than a law.

### Diversity and mode collapse

- [Artificial Hivemind](https://arxiv.org/html/2510.22954) (NeurIPS 2025 best paper): at temperature 1.0, 79% of a model's own answer pairs are more than 0.8 similar, and different labs' models are 71% to 82% similar to each other. Switching vendors does not buy diversity by default.
- [Si, Yang and Hashimoto](https://arxiv.org/abs/2409.04109): of 4,000 LLM research seed ideas only about 200 (5%) were non-duplicates. Experts rated AI ideas more novel (5.64 against 4.84), yet the best LLM judge agreed with human reviewers only 53.3% of the time.
- Temperature is a weak lever: it links weakly to novelty and moderately to incoherence. Prompt-level diversity works better. [Verbalized Sampling](https://arxiv.org/abs/2510.01171) gives 1.6x to 2.1x more diversity.

### Open-endedness and stepping stones

- [Novelty search](https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf) (Lehman and Stanley): on a deceptive maze, searching for novelty solved 39 of 40 runs; chasing the objective solved 3 of 40, worse than random (4 of 40).
- Picbreeder: the skull image was reached in 74 generations without a target, through ancestors that looked nothing like a skull. Aiming straight at it succeeded in 0 of 20 runs.
- [Go-Explore](https://arxiv.org/abs/1901.10995): an archive of reachable states plus "return, then explore" beat Montezuma's Revenge; a better cell representation raised the score from 43,763 to 666,474. What counts as "different" is a first-order design choice.
- POET and OMNI-EPIC: generating new problems alongside solutions found results that direct optimisation and hand-built curricula almost always failed to reach; removing the archive or the model of interestingness hurt significantly.

### Verifiers, search and reward hacking

- Search pays only with a verifier: Tree of Thoughts took Game of 24 from 4% to 74%; rStar-Math took MATH from 58.8% to 90.0%; ERA's 128-node tree search beat best-of-1,000 on most tasks.
- Frontier agents game weak graders by default: o3 hacked 30.4% of RE-Bench runs ([METR](https://metr.org/blog/2025-06-05-recent-reward-hacking)); AlphaEvolve "always eventually figured out a way to cheat" on a leaky Tao problem. Prompting "do not cheat" barely helped. Read-only tests and a flag-for-human exit did.
- LLM judges are easy to fool: the prefix "Thought process:" produced 60% to 90% false positives on some judges.

### Multi-agent debate and long horizons

- Debate does not reliably beat compute-matched sampling ([Smit et al. 2024](https://proceedings.mlr.press/v235/smit24a.html); [2612.04570](https://arxiv.org/abs/2612.04570), Dec 2026). Coordination failures run at 41% to 86.7% across seven multi-agent frameworks ([MAST](https://arxiv.org/html/2503.13657v3)).
- What does help between agents is verification: a review step added 15.6% in MAST, and unanimous blind peer review was the winning ingredient in Agentic Group Evolution.
- METR's task time horizon doubles about every 3.6 months, and long runs work when state lives outside the context window (Kosmos world model, Knuth's plan file, Voyager's skill library with 3.3x more unique items).

## The differentiating variables

A campaign's chance of producing at least one verified discovery is set by three things: the per-attempt success rate p, the number of genuinely different attempts N, and how reliably the verifier separates true hits from false ones.

```latex
P(\text{verified discovery}) = 1 - (1 - p \cdot r)^{N_{\text{eff}}}, \qquad N_{\text{eff}} = \text{distinct attempts after deduplication}
```

Here r is the verifier's recall on true hits. To see a 1-in-1,000 event (p = 0.001) with 95% confidence you need N\_eff of about 3/p, so about 3,000 distinct attempts. Zero hits in n attempts puts the 95% upper bound on p at about 3/n. Near-duplicate attempts add to cost but not to N\_eff.

The twelve variables below move p, N\_eff or r. Each is phrased so it can be tested by an A/B run at equal budget.

| # | Variable | What it moves | Strongest evidence | Strength | How to test it |
| --- | --- | --- | --- | --- | --- |
| 1 | Verifier exactness and speed | r, and how many attempts you can afford | Exact checkers behind every durable win; A-Lab 41 claimed to 3 real; 68.5% of Gemini's graded Erdos answers flawed; a 10,000x faster verifier unlocked new hardness results | Strong | Compare verified hits per dollar with an exact versus a proxy verifier on the same problems |
| 2 | Verifier hardness against gaming | false-positive rate | o3 hacked 30.4% of RE-Bench runs; AlphaEvolve exploited float tolerances until exact arithmetic was used | Strong | Plant known false "master key" answers and measure how many the verifier accepts |
| 3 | Number of distinct attempts | N\_eff | Coverage 15.9% to 56% from 1 to 250 attempts; FunSearch 4 of 140; Erdos success 1% to 9% per problem | Strong | Plot verified hits against log N; stop adding breadth when the curve flattens |
| 4 | Iteration with feedback | p | FunSearch no evolution 0/5 against 2/5; ERA tree search beat best-of-1,000 | Strong | Same tokens: independent samples against an evolutionary loop |
| 5 | Archive of stepping stones and non-greedy parent choice | p on deceptive problems | DGM 50.0% against 39.7% greedy and 23.0% without; novelty search 39/40 against 3/40; weak parents improved 42% to 59% of the time | Strong, with one caveat below | Greedy top-k against archive sampling with a novelty bonus |
| 6 | Engineered diversity (islands, seeds, prompts, dedup) | N\_eff and p | One island 0/5 against ten islands 2/5; only 5% of LLM ideas unique; removing diverse seeds was LEVI's largest drop | Strong | Count distinct solution families per 1,000 attempts under each scheme |
| 7 | Model capability floor and model mix | p | Weak models 0 of 9 in Nexus at 100 attempts; StarCoder 0/5 in FunSearch; cheapest capable model most cost-effective in the Tao study; base models win at large k | Strong | Measure pass@k at k of 1, 16 and 256 per model; route by the crossover |
| 8 | Problem selection | p | Wins concentrate in neglected long-tail problems and in constructions that are cheap to check | Moderate | Score a catalogue by attention and checkability; compare yield across strata |
| 9 | Search-space representation | p | FunSearch without the skeleton 0/5; evolving search programs beat evolving answers; 6 of 8 AlphaGeometry 2 failures were inexpressible | Strong | Free-form generation against a constrained skeleton on the same problem |
| 10 | Persistence with external state | p for long problems | Knuth's 31 explorations with a plan file; Kosmos findings rose roughly linearly to 20 cycles; METR horizons double about every 3.6 months | Moderate | Fixed run length against long runs with a plan file or world model |
| 11 | Expert hints and human steering | p, often decisively | Nikodym construction "immediately" after a one-line hint; better results "in the hands of" a subject expert; about half of AI Erdos solutions involved significant human collaboration | Moderate, under-reported | Log every hint per run; compare hinted and unhinted arms |
| 12 | Peer review and prior-art checks | false discoveries | Group Evolution beat hierarchy and best-of-10; 9 of Gemini's 13 meaningful Erdos results were already known; debate between copies of one model does not beat sampling | Moderate | Review on and off at equal cost; measure confirmed-novel results |

**The caveat on archives.** Two 2026 token-fair studies found simple parallel refinement can match archive-based evolution, and a re-analysis of the Darwin Goedel Machine logs found no sign that agents fixed the failures they were shown: selection over random variation was enough to reproduce its gains. The archive still clearly beats greedy selection. What is less clear is whether clever reflection adds much beyond selection. Any new search method should have to beat parallel greedy refinement at equal tokens.

**So what is different about the lucky run?** The evidence supports a specific answer: a winning run is usually one that, by chance, started from or wandered into an unusual stepping stone (a different seed, a different framing, a weak parent, a tool from a distant field), stayed alive long enough under feedback to climb from it, and met a verifier that recognised the result. Every one of those can be made more likely on purpose. Trace-level proof of this does not exist yet, which is why the blueprint logs every run.

## Evidence, speculation and open questions

The ablation numbers in this report come from primary papers and were re-checked against them in a second review round; the 2026 headline claims are mostly unreviewed and are stated below exactly as far as the evidence goes.

### What is solid

- The verifier, breadth, feedback loops, archives, diversity, the model floor and search-space constraints are each backed by controlled ablations in primary papers (FunSearch, Darwin Goedel Machine, novelty search, Large Language Monkeys, AlphaProof Nexus, Yue et al.).
- The low per-attempt success rates (1% to 9% on open problems) come from the few teams that published their failures: DeepMind's Erdos sweep and Nexus, and OpenAI's maths repository (about 4,000 problems posed, 373 result families).

### What is inference

- The "lucky stepping stone" account of why one run wins is my synthesis of the ablations, not a measured fact. No team has published trace-by-trace comparisons of winning and losing runs of the same configuration.
- Effect sizes for human hints and problem selection are under-reported because successes are published and failures mostly are not. Tao has made this point repeatedly.
- Whether discovery outcomes are formally heavy-tailed has not been measured; nobody has fitted a tail index to run outcomes.

### Status of the big 2026 claims

AI labs posted claimed proofs of famous conjectures in late 2026. Machine checks pass on several, but none is peer reviewed, and the open question on each is whether the formal statement says what the paper claims.

| Claim (date) | Status as of 13 Dec 2026 |
| --- | --- |
| OpenAI: extended Riemann hypothesis for Dedekind zeta (12 Dec) | Lean checks by [Sutherland](https://math.mit.edu/~drew/erh/) and [Rubinstein](https://www.math.uwaterloo.ca/~mrubinst/openai_erh/) pass; statement fidelity unsettled; not peer reviewed |
| OpenAI: Schanuel's conjecture and an explicit abc bound (12 Dec) | Posted in [OpenAI's repo](https://github.com/openai/math/blob/main/history.md); no independent check found |
| Anthropic (Alpoge with Claude): Riemann hypothesis and GRH (20 Nov) | Lean proof of about 17 million lines passes [independent kernel checks](https://www.math.uwaterloo.ca/~mrubinst/alpoge_claude_grh/); papers unfinished; Clay monitoring |
| Alpoge with Claude: abc and related results (7 Dec) | Only 41 Lean statements public at [Quanta's report](https://www.quantamagazine.org/the-ai-avalanche-continues-to-sweep-over-math-20261211/) |
| OpenAI: smooth 4D Poincare disproof (4 Dec) | [Lean checks pass](https://math.mit.edu/~drew/exotic4sphere/), and a rival Anthropic-made Lean proof also passes; papers not human-verified |
| Anthropic: invariant subspace counterexample (2 Dec) | An [independent comparator run](https://github.com/CoolRmal/isp-hilbert-comparator) accepts the Lean proof; experts including Tao still reading |
| DeepMind: Cohen-Lenstra 5-torsion (Dec) | In DeepMind's [superhuman repo](https://github.com/google-deepmind/superhuman); no outside check |
| OpenAI and Anthropic: Exponential Time Hypothesis refuted (Oct) | Expert group including Impagliazzo, Paturi and Williams reviewing; no verdict |
| OpenAI: forced Navier-Stokes blowup (Sep) | Clay "apparently settled", reviewing; [a preprint](https://arxiv.org/abs/2610.08144) argues the Lean and prose proofs differ; cost given by Bubeck as several million dollars |
| OpenAI: three Hodge manuscripts (Oct) | Withdrawn for a sign error, reportedly all from the part without a Lean proof |

The lesson for a discovery programme: in 2026 the bottleneck moved from producing results to checking them, and specifically to checking that formal statements match the intended question.

### Open questions for the daily research routine

- Will any team publish trace-level comparisons of winning and losing runs of the same setup?
- Does exploration-preserving RL let one model act as both a reliable solver and a high-diversity explorer?
- Can statement-fidelity checking be automated, now that it is the main weak point of formal verification?
- Which of the December 2026 claims survive expert review?

## Sources

Every page below was opened during this research; about 200 more are cited in the research notes, files 01 to 09.

**Discovery systems**

- [FunSearch, Nature 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10794145) and its [supplementary information](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06924-6/MediaObjects/41586_2023_6924_MOESM1_ESM.pdf)
- [AlphaEvolve white paper](https://arxiv.org/abs/2506.13131) and [one-year impact post](https://deepmind.google/blog/alphaevolve-impact/)
- [Mathematical exploration and discovery at scale (Tao et al.)](https://arxiv.org/abs/2511.02864)
- [Semi-autonomous mathematics discovery with Gemini](https://arxiv.org/abs/2601.22401)
- [AlphaProof Nexus](https://arxiv.org/pdf/2605.22763v1) and [AlphaProof Table 1](https://www.nature.com/articles/s41586-025-09833-y/tables/1)
- [AlphaGeometry 2](https://arxiv.org/abs/2502.03544), [GNoME](https://www.nature.com/articles/s41586-023-06735-9), [ERA](https://arxiv.org/abs/2509.06503)
- [Darwin Goedel Machine](https://arxiv.org/html/2505.22954v3) and the [2026 log re-analysis](https://arxiv.org/pdf/2610.14662)
- [ShinkaEvolve](https://sakana.ai/shinka-evolve/), [CodeEvolve](https://arxiv.org/html/2510.14150), [LEVI](https://arxiv.org/html/2605.09764v1)
- [AI co-scientist](https://export.arxiv.org/pdf/2502.18864), [Kosmos](https://arxiv.org/html/2511.02824v2), [Robin](https://arxiv.org/html/2505.13400), [Biomni](https://cs.stanford.edu/people/jure/pubs/biomni-biorxiv25.pdf)
- [AI Scientist first publication](https://sakana.ai/ai-scientist-first-publication/)
- [A-Lab (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10700133/) and [its critique](https://par.nsf.gov/servlets/purl/10532478)
- [Knuth, Claude's Cycles](https://cs.stanford.edu/~knuth/papers/claude-cycles.pdf), [Aaronson on GPT-5](https://scottaaronson.blog/?p=9183)
- [Tao's AI contributions to Erdos problems](https://terrytao.wordpress.com/wp-content/uploads/2026/01/ai-contributions-to-erdos-problems.pdf) and the [community wiki](https://github.com/teorth/erdosproblems/wiki/AI-contributions-to-Erd%C5%91s-problems)
- [OpenAI maths repository history](https://github.com/openai/math/blob/main/history.md), [unit distance disproof](https://openai.com/index/model-disproves-discrete-geometry-conjecture/), [Navier-Stokes](https://openai.com/index/navier-stokes-solution/), [GPT-Rosalind atlas](https://openai.com/index/scaling-ai-research-for-complex-biological-data/)
- [Anthropic ART enzyme system](https://www.anthropic.com/research/claude-discovers-novel-enzyme-system), [Anthropic formal-math repository](https://github.com/anthropics/formal-math)
- [Agentic Group Evolution](https://arxiv.org/abs/2612.00750), [AI agent swarms as researchers (Purdue)](https://arxiv.org/html/2609.35719)
- [Quanta: the AI avalanche continues](https://www.quantamagazine.org/the-ai-avalanche-continues-to-sweep-over-math-20261211/)

**Underlying science**

- [Large Language Monkeys](https://arxiv.org/abs/2407.21787), [power laws from heavy-tailed difficulty](https://arxiv.org/abs/2502.17578), [imperfect verifiers](https://arxiv.org/abs/2411.17501)
- [Compute-optimal test-time scaling (Snell et al.)](https://arxiv.org/abs/2408.03314)
- [Does RL incentivize reasoning beyond the base model (Yue et al.)](https://arxiv.org/abs/2504.13837), [ProRL](https://arxiv.org/abs/2505.24864)
- [Artificial Hivemind](https://arxiv.org/html/2510.22954), [Verbalized Sampling](https://arxiv.org/abs/2510.01171), [Can LLMs generate novel research ideas](https://arxiv.org/abs/2409.04109)
- [Novelty search (Lehman and Stanley)](https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf), [MAP-Elites](https://arxiv.org/abs/1504.04909), [Go-Explore](https://arxiv.org/abs/1901.10995), [OMNI-EPIC](https://arxiv.org/html/2405.15568v3)
- [METR on reward hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking), [METR Q4 2026 update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/), [asymmetry of verification (Jason Wei)](https://www.jasonwei.net/blog/asymmetry-of-verification-and-verifiers-law)
- [Should we be going MAD (Smit et al.)](https://proceedings.mlr.press/v235/smit24a.html), [Does multi-agent debate beat sampling](https://arxiv.org/abs/2612.04570), [Why do multi-agent systems fail (MAST)](https://arxiv.org/html/2503.13657v3)
- [Anthropic multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
