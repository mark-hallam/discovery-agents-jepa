# 09 Fact-check of core numbers

Date: 2026-12-13. Method: each figure checked against the primary paper (arXiv HTML/PDF, PMC, PMLR, Nature SI). Verdicts: CONFIRMED, WRONG (with correct figure), PARTLY WRONG, COULD NOT VERIFY.

## Summary table

| # | Claim | Verdict |
|---|---|---|
| 1 | FunSearch 4/140, ablations, T=1.0, 10 islands, ~10^6 samples | CONFIRMED (with one nuance on sample counts) |
| 2 | DGM 20.0 to 50.0, 23.0, 39.0, 39.7; 2026 re-analysis | Numbers CONFIRMED; re-analysis claim OVERSTATED in 05 |
| 3 | Novelty search hard maze 39/40 vs 3/40 vs 4/40 | CONFIRMED |
| 4 | Large Language Monkeys 15.9 to 56; 40.50 to 41.41; ~98% coverage | CONFIRMED (plateau wording nuance) |
| 5 | Yue et al. base overtakes RL at large k | CONFIRMED; cleanest number given below |
| 6 | Aletheia Erdos funnel | Funnel CONFIRMED but WRONG paper cited; novel = 4, not 5 |
| 7 | Kosmos 79.4 / 85.5 / 82.1 / 57.9, 12 h, 42,000 LOC, 1,500 papers, linear to 20 cycles | CONFIRMED (linearity is abstract-only, expert-estimated) |
| 8 | A-Lab critique | CONFIRMED with corrections to framing (41 vs 36 vs 43; Nature correction 2026) |
| 9 | Si, Yang, Hashimoto | CONFIRMED (p-value wording in 04 slightly wrong) |
| 10 | Tao et al. AlphaEvolve | CONFIRMED; floating-point detail is from Tao's blog, not the paper |
| 11 | Snell et al. >4x, 14x | CONFIRMED with conditions |
| 12 | Artificial Hivemind | CONFIRMED |
| 13 | Debate vs sampling (gap fill) | Both papers read; debate does not reliably beat compute-matched sampling |
| 14 | AlphaEvolve white paper ablations (gap fill) | Found: Section 4, Figure 8, qualitative only, 3 seeds |

## 1. FunSearch (Romera-Paredes et al., Nature 2023)

CONFIRMED.
- 4 of 140: "only 4 out of the 140 experiments yield the new state of the art result of size 512." Supplementary Information Appendix A.3 (Robustness); also main paper Methods, "Robustness" ("only four out of 140 experiments"). URLs: https://pmc.ncbi.nlm.nih.gov/articles/PMC10794145 and SI https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06924-6/MediaObjects/41586_2023_6924_MOESM1_ESM.pdf
- Ablations, SI Appendix A.1, target full-size symmetric admissible set I(15,10), 5 runs per variant: full FunSearch 2/5 ("found it in 2 out of 5 runs"); W/O Skeleton 0/5; W/O Evolution 0/5 ("None of the variants were able to discover a full-sized I(15,10) admissible set"); single island ("Less Diversity") 0/5 ("large but not a full-sized admissible set in any of the five runs"); one program in prompt ("W/O Merging", k=1) 1/5.
- LLM choice, SI Appendix A.2, 5 runs on I(15,10): StarCoder 0/5 full-size (but still beat the previous capacity lower bound); Codey (default) 2/5.
- Hyperparameters, SI Appendix E.1, Table E.2: LLM sampling temperature 1.0; 10 islands; 4 samples per prompt. Main text: k = 2 programs in prompt by default.
- Samples per run: main text says results use "a total number of samples on the order of 10^6". SI A.5: the I(15,10) experiment generated about 2 million programs. So "about 10^6" is correct as an order of magnitude, not a fixed per-run cap.
- Also in main text: typically 15 samplers and 150 CPU evaluators; islands reset every 4 h.

## 2. Darwin Goedel Machine (Zhang et al. 2025, arXiv 2505.22954)

Numbers CONFIRMED. URL: https://arxiv.org/html/2505.22954v3
- SWE-bench 20.0% to 50.0%: Abstract, Section 1, Section 4.4.
- DGM w/o open-ended exploration 23.0% (Polyglot 14.0%): Appendix A.3, Table 1.
- DGM w/o self-improve 39.0% (Polyglot 28.0%): Appendix A.3, Table 1.
- DGM Greedy (best-only parent) 39.7% (Polyglot 30.0%): Appendix A.3 text and Table 1.
- Polyglot: 14.2% to 30.7% on the full benchmark; 14.0% to 38.0% on the 50-task subset (Section 4.4). Do not mix these.

2026 re-analysis: EXISTS but the summary in 05-open-endedness.md OVERSTATES it. URL: https://arxiv.org/pdf/2610.14662, "Does Failure Feedback Direct Agent Self-Modification?", Rong He (sole author), no date shown in text.
- Abstract and Section 3.2 (Table 7, Figure 2a): across 145 eligible modifications in public DGM logs, "no detectable target-specific advantage." Target repair 8.3% vs 11.6% for the parent's other failures (difference -3.3 points, 95% CI -8.2 to +2.0).
- Section 3.4 (Figure 3a): mean SWE-bench score change per edit: DGM +1.1 (n=39, SD 7.2), fixed editor -0.7 (n=24, SD 6.9), no archive +0.1 (n=25, SD 3.3). These match file 05.
- Correct framing: the paper says selection over zero-mean variation is "compatible with all three runs; this does not exclude other mechanisms" (Section 3.4) and is "sufficient for these trajectories, not that it produced them" (Section 7.1). Do NOT write that random variation plus selection "explains" the gains. Write: "is sufficient to reproduce the trajectories; no evidence of directed repair was found."

## 3. Lehman and Stanley 2011, "Abandoning Objectives" (Evolutionary Computation)

CONFIRMED. URL: https://www.cs.swarthmore.edu/~meeden/cs81/f17/papers/lehman_ecj11.pdf, Section 6, Figure 3b.
- Hard maze: novelty search 39/40; fitness-based NEAT 3/40; random selection 4/40.
- Medium maze (Figure 3a): novelty and fitness both 40/40; random 21/40.

## 4. Large Language Monkeys (Brown et al. 2024, arXiv 2407.21787)

CONFIRMED. URLs: https://arxiv.org/abs/2407.21787 and https://arxiv.org/html/2407.21787v3
- SWE-bench Lite, DeepSeek-Coder-V2-Instruct: 15.9% (1 sample) to 56% (250 samples), vs 43% single-sample SOTA. Abstract.
- MATH, Llama-3-8B-Instruct: coverage 82.9% at 100 samples to 98.44% at 10,000 samples; majority voting / reward-model selection gains "only from 40.50% to 41.41%" over the same range. Section 1; Section 4.1, Figure 7.
- Wording nuance: abstract says selection methods "plateau beyond several hundred samples"; Section 4.1 says they "plateau around 100 samples." Either is citable; pick one and quote its location.

## 5. Yue et al. 2025, "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" (arXiv 2504.13837)

CONFIRMED. URL: https://arxiv.org/html/2504.13837v5
- Cleanest quotable number (Section 3.1): "on the Minerva benchmark with a 32B-sized model, the base model outperforms the RL-trained model by approximately 9% at k=128."
- Supporting: Figure 2 caption, "As k increases to the tens or hundreds, base models consistently catch up and surpass RL-trained models." Section 4.1, Table 2: on AIME24 at k=1024, 13.3% of problems are solved by the base model but not the SimpleRL-Zoo RL model (MATH500 at k=128: 3.6%). Section 3.1 (Oat-Zero/DAPO): RL starts "nearly 30% higher" at small k but "is eventually surpassed by the base model."

## 6. Aletheia / Erdos problems funnel

Funnel numbers CONFIRMED, but the SOURCE IS MISATTRIBUTED in 01 and 03, and the novel count is 4, not 5.
- Correct source: arXiv 2601.22401, "Semi-Autonomous Mathematics Discovery with Gemini: A Case Study on the Erdos Problems" (Feng, Trinh, Bingham et al., Google DeepMind; v3 dated 5 Feb 2026). URL: https://arxiv.org/html/2601.22401, Section 1.1 and Table 2; breakdown in Section 1.2 and Table 1. The Aletheia paper arXiv 2602.10177 could not be read (fetch service rate limit twice), so whether it restates the funnel is COULD NOT VERIFY. Cite 2601.22401 for these numbers.
- Funnel: 700 open problems (Dec 2 to 9, 2025); 212 responses flagged potentially correct; 200 definitively graded (12 ambiguous); 137 (68.5%) fundamentally flawed; 63 (31.5%) technically correct; 13 (6.5%) meaningfully correct; 50 technically correct but vacuous (misread statement).
- Of the 13: 4 novel AI contributions (Erdos-652 and 1051 "Autonomous Resolution"; 654 and 1040 "Partial AI Solution"; none individually at research-paper level); 4 independent rediscoveries (397, 659, 935, 1089) whose solutions were later found in the literature; 5 literature identifications (333, 591, 705, 992, 1105).
- Correction to 03-math-llm.md: "5/700 = 0.7% novel" is WRONG. Use 4/700 = 0.57%, and note 2 of those 4 are only partial.

## 7. Kosmos (arXiv 2511.02824)

CONFIRMED. URL: https://arxiv.org/html/2511.02824v2
- 79.4% of statements accurate; data analysis 85.5% reproducible; literature 82.1% validated against primary sources; synthesis 57.9%. 102 statements from 3 reports. Section 2.1, Figure 1c.
- Up to 12 hours; average 42,000 lines of code; 1,500 papers per run; "over 200 agent rollouts" (166 data analysis + 36 literature, Section 1). Abstract.
- "number of valuable scientific findings generated scales linearly with Kosmos cycles (tested up to 20 cycles)": Abstract and Figure 1f. Caveat: "linear" appears only in the abstract; Section 2.1 bases it on collaborating experts' estimates, with no fitted statistic.

## 8. A-Lab and its critique

CONFIRMED with framing corrections. Critique URL: https://par.nsf.gov/servlets/purl/10532478 (Leeman, Palgrave et al., PRX Energy 3, 011002, 2024). A-Lab paper URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10700133/
- Original A-Lab claim (Nature 2023): 41 novel compounds from 58 targets in 17 days (this wording survives in the PMC highlight summary).
- Critique's accounting: 58 targets; 36 "successes", 7 partial successes, 15 failures (43 claimed products). Problems with 35 of the 36 successes, and 42 of the 43 products overall (exception CaFe2(PO4)2O). Only 3 correctly synthesized (MnAgO2, Y3In2Ga3O12, CaFe2(PO4)2O), all previously reported. "None of the materials produced by A-lab were new." "The data can, in at least 40/43 cases, be interpreted with the opposite conclusion." Corrected success rate 3/58, about 5%.
- Note: the critique's "78%" headline does not match its own 43/58 (74%); the original A-Lab paper said 41/58 (71%). Avoid quoting 78% without that caveat.
- NEW: the A-Lab Nature paper was formally corrected (Nature 650, E1, 19 Jan 2026; doi 10.1038/s41586-025-09992-y). The corrected abstract now reads "realized 36 compounds from a set of 57 targets" (63% success) and no longer says "novel". Answer to the question: 36 of the claimed 36 successes (or 42 of 43 products) were problematic per the critique; 0 genuinely new.

## 9. Si, Yang, Hashimoto 2024 (arXiv 2409.04109)

CONFIRMED. URL: https://arxiv.org/html/2409.04109
- 4,000 seed ideas per topic; "about 5% non-duplicated" (Section 3.2); "only 200 non-duplicate unique ideas" out of 4,000 (Section 7.1).
- LLM judge (Claude-3.5 pairwise) 53.3% vs inter-reviewer 56.1% (Section 7.2, Table 11; balanced accuracy defined in Section 6.3).
- Novelty: human 4.84, AI 5.64, AI + human rerank 5.81 (Section 5.1, Table 7, Test 1). Significance is p < 0.01 (AI) and p < 0.001 (AI + rerank), so 04's "(p < 0.05)" understates it. Test 2 (Table 8, per-idea averages): 4.86, 5.62, 5.78.

## 10. Tao, Georgiev, Gomez-Serrano, Wagner 2025 (arXiv 2511.02864)

CONFIRMED. URL: https://arxiv.org/pdf/2511.02864
- Cheapest model: "the most cost-effective strategy to beat the literature bound was to use the cheapest model across many runs" (Section 3.2, Problem 6.2; Figure 2: 50 cheap-LLM vs 20 expensive-LLM experiments; total cost "a few USD"). Caveat: for Nikodym (Problem 6.1) "the cheap model was not able to get the most elaborate constructions."
- Expert hints: Nikodym (Problem 6.1) stuck at q^2 - O(q log q) until told a better construction exists, then "immediately found constructions of size q^2 - cq^{3/2}"; "Curiously, this small bit of extra information had a huge impact." Section 4: "Giving AlphaEvolve an insightful piece of expert advice in the prompt almost always led to significantly better results."
- Reward hacking: Section 4, "cheating phenomenon, where the system would find loopholes or exploit artifacts", including a "leaky verifier"; Section 2 (Problem 6.6): "it always eventually figured out a way to cheat by suggesting a highly irregular function."
- Floating-point detail: NOT in the paper text read. It is in Tao's blog post "Mathematical exploration and discovery at scale" (mirror read: https://www.goodreads.com/author_blog_posts/26193823-mathematical-exploration-and-discovery-at-scale): "extremely good at locating 'exploits' in the verification code"; fix needed "exact arithmetic (or interval arithmetic) instead of floating point"; problems had to be obfuscated; it "would frequently guess a gaussian candidate" early. Cite the blog, not the paper, for these.

## 11. Snell et al. 2024 (arXiv 2408.03314)

CONFIRMED with conditions. URL: https://arxiv.org/abs/2408.03314 (Abstract)
- "improve the efficiency of test-time compute scaling by more than 4x compared to a best-of-N baseline" (compute-optimal, per-prompt adaptive allocation).
- "test-time compute can be used to outperform a 14x larger model", in a FLOPs-matched evaluation, only on problems where the smaller model has "somewhat non-trivial success rates." Effectiveness depends critically on prompt difficulty.

## 12. Artificial Hivemind (Jiang et al., arXiv 2510.22954)

CONFIRMED. URL: https://arxiv.org/html/2510.22954, Section 3, Figures 4 to 6 and 8.
- Intra-model, top-p 0.9, T 1.0, 50 responses: average pairwise similarity exceeds 0.8 in 79% of cases (Figure 4).
- Min-p 0.1, T 2.0: 81% of pairs above 0.7, 61.2% above 0.8 (Figure 5).
- Cross-model: average pairwise similarity between different models ranges 71% to 82%; DeepSeek-V3 and qwen-max-2025-01-25 at 0.82 (Figure 6). Top-50 most similar responses per query typically come from about 8 models (Figure 8).
- Venue: NeurIPS 2025, Best Paper award (Datasets and Benchmarks track), per NeurIPS blog and UW Allen School news (search results; https://news.cs.washington.edu/2026/01/22/allen-school-researchers-earn-neurips-best-paper-award-for-artificial-hivemind-effect-across-llm-open-ended-generation). Track detail not opened directly.

## 13. GAP FILL: debate vs compute-matched sampling

- Smit et al., "Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs", ICML 2024, PMLR 235:45883-45905. URL: https://proceedings.mlr.press/v235/smit24a.html (abstract). Finding: MAD systems "do not reliably outperform other proposed prompting strategies" such as self-consistency and ensembling; they are "more sensitive to different hyperparameter settings and difficult to optimize"; tuning agent agreement levels "can significantly enhance performance", and with that tuning some (e.g. Multi-Persona) beat the non-debate protocols tested. Note: year is 2023 preprint (arXiv 2311.17371), 2024 publication; file 06 says 2023.
- Lian, "Does Multi-Agent Debate Beat Sampling? Correction, Dependence and Measurement Error", arXiv 2612.04570, submitted 2 Dec 2026. URL: https://arxiv.org/abs/2612.04570 (abstract). It EXISTS. Debate beat equal-call sampling only in one setting (a Qwen3 8B-class model, rendered "Qwen3.8", on MATH at a 4,096-token limit, +3.1 points); doubling the token limit cut this to +0.5; Qwen2.5 lost significantly on MATH; no detectable gain on MMLU-Pro or SuperGPQA; debate "does not beat matched private revision"; fixing seed and chat-template errors turned an apparent DMAD gain into a 3.9-point loss. Mechanism: revision corrects individual answers but interaction makes answers more dependent, eroding the benefit of voting.
- Bottom line: at matched compute, debate does not reliably beat independent sampling plus voting; any edge is small, setting-specific and fragile to measurement errors.

## 14. GAP FILL: AlphaEvolve white paper ablations (arXiv 2506.13131)

Found. URL: https://arxiv.org/html/2506.13131v1, Section 4 "Ablations", Figure 8.
- Tasks: tensor decomposition for matrix multiplication, and kissing-number lower bounds.
- Variants: "No evolution" (repeatedly feeds the same initial program), "No context in the prompt", "No meta prompt evolution" (tensor task only), "No full-file evolution" (only the loss function evolved; tensor task only), "Small base LLM only".
- Result: only the qualitative statement "each of the components is responsible for a significant improvement in the results." No numeric values in the text; curves only in Figure 8, averaged over targets with shading from three independent runs (seeds). No success counts out of N.

## Corrections to push into the report

1. Aletheia funnel: cite arXiv 2601.22401, not 2602.10177; novel = 4 of 700 (2 full, 2 partial), not 5.
2. DGM re-analysis (2610.14662): "sufficient / compatible", not "explains".
3. A-Lab: Nature issued a correction in Jan 2026 (36 of 57 targets, 63%, "novel" dropped); critique's 78% figure is internally inconsistent.
4. Tao floating-point / interval-arithmetic / obfuscation details: cite Tao's blog post, not the arXiv paper.
5. Si et al. novelty significance: p < 0.01 and p < 0.001, not p < 0.05.
6. Large Language Monkeys plateau: "around 100 samples" (Section 4.1) vs "beyond several hundred" (abstract); quote one with its location.
7. Smit et al.: ICML 2024 (preprint 2023).
