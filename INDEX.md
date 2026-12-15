# Discovery agents: index

Purpose: find what differentiates agent runs that make breakthrough discoveries, reproduce it, then scale to a swarm.
Last full research pass: 13 Dec 2026 (UTC). Daily findings go in daily/ (one dated file per run).

## Deliverables
- Report: What makes discovery agents different. docs/what-makes-discovery-agents-different.md
- Blueprint: Discovery swarm blueprint. docs/discovery-swarm-blueprint.md

## Headline findings (fact-checked)
1. The 1-in-1,000 run is a lucky draw from a distribution the system design sets. P(discovery) = 1 - (1 - p*r)^N_eff.
2. No published study compares traces of winning vs losing runs of the same config. This is the open gap; the run ledger in the blueprint is meant to fill it.
3. Exact, cheap, hard-to-game verifier is present in every durable win. Proxy verifiers collapse: Gemini Erdos sweep 68.5% of graded answers flawed; A-Lab claims went to 3 of 58 correct, none new (Nature correction Jan 2026).
4. Attempts sized to rarity: ~3/p attempts for 95% chance of a 1-in-p event. FunSearch cap set record in 4 of 140 experiments.
5. Feedback loop plus archive beats one-shot: FunSearch no evolution 0/5 vs 2/5; DGM archive 50.0%, greedy 39.7%, no exploration 23.0%.
6. Engineered diversity: FunSearch one island 0/5; ~5% of 4,000 LLM ideas unique (Si et al.); RL-tuned models lose to base models at large k (Yue et al.).
7. Capability floor: weaker models 0 of 9 in AlphaProof Nexus test; strong model 9/9 with basic loop; full agent 2x to 5x cheaper on hardest.
8. Right problems: neglected long-tail, cheap-to-check constructions. Gemini Erdos: 13 meaningful results, 4 genuinely new (arXiv 2601.22401), 9 already known.
9. Constrained search space (skeleton, evolve search programs not answers).
10. Expert hints at the decisive moment (Tao et al. Nikodym hint).
11. Guards: prior-art check, statement-fidelity check (50 of 63 "correct" Gemini answers solved a misread problem), anti reward hacking.
12. Multi-agent debate rarely beats compute-matched sampling (arXiv 2612.04570); cross-model peer review does help.

## Research files (research/)
- 01-deepmind.md: FunSearch, AlphaEvolve, Tao et al., Aletheia, AlphaProof, AG2, GNoME. (Note: says "5/700" novel Erdos; correct is 4, source arXiv 2601.22401.)
- 02-ai-scientists.md: co-scientist, Sakana AI Scientist, Robin, Kosmos, Lila, A-Lab, DGM, ShinkaEvolve, Anthropic ART.
- 03-math-llm.md: Erdos episodes, Nexus, Knuth, Aaronson, OpenAI maths repo, hit rates.
- 04-sampling-science.md: repeated sampling, pass@k, test-time compute, mode collapse. (Si et al. p-value should read p<0.01.)
- 05-open-endedness.md: novelty search, MAP-Elites, Go-Explore, POET, islands. (DGM re-analysis overstated: "compatible with", not "explains".)
- 06-agent-mechanisms.md: long-horizon state, debate vs review, skip list.
- 07-latest-2026.md: 2026 sweep and watch list. Has errors; trust 08 where they differ.
- 08-factcheck-2026.md: verdicts and safe wording for 2026 claims.
- 09-factcheck-core.md: verdicts on 14 core numbers.

## Watch list for the daily routine
- openai/math history, anthropics/formal-math, google-deepmind/superhuman repos
- erdosproblems.com AI contributions thread; Tao on Mathstodon
- lab news pages: DeepMind, OpenAI, Anthropic, Sakana, FutureHouse/Edison, Lila
- arXiv new lists: cs.AI, cs.MA, cs.LO, math.NT, math.CO, math.AG, cond-mat.mtrl-sci, q-bio.GN
- Quanta Magazine
- Priority signal: any paper that compares winning vs losing traces, ablations with seeds, hit rates per attempt, or cost per verified result.

## Open questions
- Trace-level differences between winning and losing runs (nobody has data).
- How much of DGM-style archive gain is stepping stones vs extra sampling.
- Whether yield per problem holds outside maths and code.

## Scientist profiles JEPA lab (15 Dec 2026)
- Result: scientist-profile agents made all 5 verified finds (5/36 attempts), plain and control 0/36 each, same budget. Same mean score, wider spread. Best find: coding-rate (log-det) regulariser in place of SIGReg, 0.917 vs PCA-16 0.865 on fresh seeds.
- Results doc: docs/scientist-profiles-jepa-lab-results.md
- Files: lab/ (profiles.md, task_prompt.md, harness/, candidates/, ledger/attempts.jsonl).
- Open question: is it the scientist framing or the "question the given" instruction? Next lab should isolate it.
