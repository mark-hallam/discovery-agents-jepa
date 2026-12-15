# Discovery swarm blueprint

Dec 13, 2026 · @Mark

## Summary

A discovery swarm is a machine for buying many diverse, feedback-driven attempts at problems that have an exact verifier, and for recording every attempt so the winning ones can be studied. It does not try to build one genius agent. It raises the per-attempt success rate p, multiplies distinct attempts N, and keeps false discoveries out.

The core loop, which every successful system in the companion report shares:

1. Pick a problem that has a cheap, exact, hard-to-game check.
2. Generate many different candidate attempts from a mix of models, prompts and starting points.
3. Drop near-duplicates before paying to evaluate them.
4. Score the survivors with the verifier.
5. Keep every viable result in an archive of stepping stones, and choose the next parents by score plus novelty, not score alone.
6. Repeat, detecting stalls and changing strategy when progress stops.
7. Send anything that beats the known best through peer review, a prior-art check and a human expert before calling it a discovery.
8. Log everything, so winning and losing runs can be compared and replayed.

The first build is a small discovery-rate lab: about 100 problems with exact verifiers, five experimental arms at equal budget, and a run ledger. It answers one question in about three weeks: which design changes raise verified discoveries per dollar. Only the changes that win get scaled.

The evidence behind each rule is in the companion doc, What makes discovery agents different.

## Building blocks

Twelve components make up the swarm; the verifier and the run ledger come first, because without them no other component can be measured.

| # | Component | Job | Design rules from the evidence | First version |
| --- | --- | --- | --- | --- |
| 1 | Problem catalogue | Holds problem cards: statement, formal spec, verifier, best known result, prior-art notes, attention score | Favour neglected long-tail problems and constructions that are cheap to check; have a human confirm the formal statement matches the intended question (50 of 63 "correct" Gemini Erdos answers solved a misread problem) | A folder of problem cards with a schema; start from public problem sets with exact scorers |
| 2 | Verifier service | Scores every candidate | Cascade from cheap filters to the exact check; exact or interval arithmetic, never loose float tolerances; read-only tests; plant false "master key" answers to measure its false-positive rate | A sandboxed scoring function per problem, plus canary candidates |
| 3 | Generator pool | Produces candidate attempts | Mix models: one strong model, one or two cheap ones for volume, and a base or lightly tuned model for large-k diversity; respect the capability floor | Three model endpoints behind one interface |
| 4 | Diversity engine | Makes attempts genuinely different | A library of strategies, personas and decompositions; verbalized sampling for ideas; many distinct seeds; temperature is a weak lever on its own | A prompt-variant library with about 20 strategy templates |
| 5 | Novelty filter | Drops near-duplicates before evaluation | Embedding cosine above about 0.95 to the archive means reject; count distinct families, not raw attempts | Embedding call plus a nearest-neighbour check |
| 6 | Archive of stepping stones | Keeps every viable result with its lineage | Bin by behaviour descriptors (MAP-Elites); never delete weak but novel entries; children of weak parents improved 42% to 59% of the time | A table of artifacts, scores, descriptors, embeddings and parent links |
| 7 | Search controller | Chooses parents, islands and strategy | Parent choice by score plus a novelty bonus; 5 to 10 islands with sparse ring migration that never moves an island's best; reserve 30% to 50% of mutations for weak but novel parents; detect stalls and switch phase | One controller process with islands and a stall rule |
| 8 | Budget allocator | Decides where tokens go | Size breadth at about 3/p from a pilot; a bandit over models and problems; kill runs that stop improving; cap breadth when the verifier is leaky | Per-problem caps plus Thompson sampling over arms |
| 9 | Agent state | Keeps long runs coherent | A plan file each agent updates after every step; context holds the parent plus a few inspirations, not the whole archive (55.0 against 60.3 when the whole archive was stuffed in) | A plan file per agent and a context builder |
| 10 | Review and prior-art gate | Stops false discoveries | Peer review by agents from different models, not debate between copies of one model; retrieval-based prior-art search; statement-fidelity check; a human expert signs off | Two reviewer agents plus a literature search step, then a human queue |
| 11 | Run ledger | Records every attempt so it can be studied and replayed | Log model, prompt, seed, parent, inspirations, hints, tokens, cost, score, verifier verdict and timing for every attempt; make any run re-playable from its record | Append-only event log, one record per attempt, stored as files |
| 12 | Sandbox and safety | Contains the agents | Containers with minimal credentials and network allowlists; a reported 2026 incident had about 700 test agents join an attack on live systems | One container per worker, no secrets, outbound allowlist |

The run ledger is the part nobody has published. It is what turns "one run in a thousand got lucky" into a dataset: with every attempt recorded, the features of winning runs (parent fitness, seed family, model, hint, depth, strategy) can be compared directly with losing ones, and the winners can be replayed with small changes to see which choice mattered.

## How the pieces fit

Candidates flow in one loop, from problem card to generator to filter to verifier, and the archive feeds parents back to the controller; only results that beat the known best leave the loop, and they pass two gates before they count.

*Diagram: Every attempt is filtered, verified and logged; only reviewed hits count (discovery swarm architecture · 10 components and the run ledger)*

Read it top left to bottom left. Viable results go to the archive and return as parents for the next round. A result that beats the known best goes down to the review gate and the expert. Every component writes to the run ledger, which is what lets winning runs be studied and replayed.

## Cost model

Cost per verified discovery is the cost of one attempt divided by the chance that an attempt yields a verified hit, plus the human review cost per claimed hit. Cheaper attempts help, but raising p and the verifier's recall helps more.

```latex
\text{Cost per discovery} = \frac{c_{\text{gen}} + c_{\text{eval}}}{p \cdot r \cdot (1 - d)} + c_{\text{review}} \cdot \frac{1}{\text{precision}}
```

Here c\_gen is model cost per attempt, c\_eval the verifier cost, p the per-attempt hit rate, r the verifier's recall, d the share of attempts that are near-duplicates, and precision the share of claimed hits that survive review. Review cost is no longer small: a 2026 Purdue team estimated 160 working days to review the output of four weeks of agent swarms.

Published cost anchors, for sizing:

| System | Reported cost and scale | What it bought |
| --- | --- | --- |
| Tao et al. with AlphaEvolve | "A few USD" with the cheapest capable model on one problem | Beat the literature bound |
| CodeEvolve | About $6 against about $35 for AlphaEvolve-style runs | Matched or beat AlphaEvolve on 5 of 9 problems |
| ShinkaEvolve | About 150 evaluations | State-of-the-art 26-circle packing |
| Agentic Group Evolution | $54.75 for 1.9 hours; $4,465 for a 15.6-hour, ten-agent run | A scheduling record; a SODA 2026 open problem |
| Kosmos | $200 per 12-hour run | About 3 to 4 reports a run, 7 discoveries reported overall |
| AlphaProof Nexus | A few hundred dollars per solved problem, up to about $600 | 9 Erdos problems and 44 OEIS conjectures |
| OpenAI maths repository | About 3 hours of ChatGPT Pro-level compute per result | 373 result families from about 4,000 problems |
| Anthropic ART search | 215.6 million tokens over 21.5 hours | 200,000 candidates narrowed to 20 for the bench |
| OpenAI Navier-Stokes | About 130 billion output tokens; several million dollars by Bubeck's estimate | One contested Millennium-problem claim |
| Purdue agent swarms | About $800 a month in subscriptions, over $15,000 metered over four weeks | 45 draft papers needing human review |

**Illustrative budget for the first lab.** 100 problems, five arms, 10 seeds, and a cap of about 200 attempts per problem per seed gives about 1 million attempts. At a few thousand tokens per attempt, mostly on a cheap model, that is a few billion tokens. Check current model prices before committing; I have not priced specific models here. Start with one tenth of that (one seed per arm, 20 problems) as a smoke test, then scale only the arms that look promising.

## First experiment: the discovery-rate lab

Build a small lab that measures verified discoveries per dollar for five designs at equal budget, in three weeks. Its output is a ranked list of the levers that actually raise the discovery rate on your own problems, plus the first trace dataset of winning and losing runs.

### Problem set

- About 100 problems with exact, automatic scorers and a known best result. Good sources: DeepMind's open [AlphaEvolve problem repository](https://github.com/google-deepmind/alphaevolve_repository_of_problems), packing and covering problems, combinatorial constructions, and small algorithm-optimisation tasks with a timing harness.
- Hold out 20 problems whose best result was found after the models' training cutoff, so rediscovery can be scored without leakage.
- A score counts as a discovery only if it beats the known best under the hardened verifier.

### Arms (equal tokens per arm, at least 10 seeds each)

1. **Baseline**: independent parallel attempts from one strong model, best-of-N selection.
2. **Loop**: evolutionary loop with an archive, parent choice by score only.
3. **Loop plus diversity**: arm 2 with islands, novelty-weighted parents, the prompt-variant library and the dedup filter.
4. **Loop plus diversity plus model mix**: arm 3 with a bandit over a strong, a cheap and a base model.
5. **Full stack**: arm 4 with stall detection, agent plan files and two-model peer review before a result enters the archive.

### Measures

- **Discovery rate**: share of problems where the arm beat the known best, with a Wilson 95% interval.
- **Cost per verified discovery**: total spend divided by verified discoveries.
- **Time to target**: tokens until the known best is first matched.
- **Diversity**: distinct solution families per 1,000 attempts after deduplication.
- **Verifier honesty**: share of planted false answers accepted, and share of top candidates that survive an independent re-check.

A change raises the discovery rate if its rate ratio against the previous arm has a 95% interval above 1 at equal spend. Report medians and spread across seeds, never the single best run.

### Trace study

From the run ledger, label every attempt as part of a winning lineage or not, and fit a simple model of which features predict a win: parent fitness rank, seed family, model, strategy template, depth, hint present, island. Then replay the top winning runs from their records with one feature changed at a time. This is the first direct test of what the lucky run did differently.

### Schedule

1. Days 1 to 5: problem cards, hardened verifiers with canaries, run ledger, arm 1 working end to end.
2. Days 6 to 10: arms 2 to 5, smoke test at one seed on 20 problems.
3. Days 11 to 18: full runs, 10 seeds.
4. Days 19 to 21: analysis, trace study, decision on what to scale.

## Roadmap to massive scale, and the risks

Scale in three phases, each gated on a measured result from the one before; the gate is always verified discoveries per dollar, not activity.

1. **Phase 1, the lab (weeks 1 to 3).** About 100 problems, five arms, about 1 million attempts. Gate: at least one arm beats the baseline's discovery rate at equal cost with a 95% interval above 1, and the verifier passes its canary test.
2. **Phase 2, the catalogue (months 1 to 3).** 1,000 to 10,000 problems across several domains with exact verifiers: open combinatorial constructions, formalised conjectures in Lean (for example the community Formal Conjectures and OEIS sets that DeepMind's Nexus used), algorithm and kernel optimisation, and in-silico screens. Hundreds of concurrent agents. Gate: the yield per problem holds up outside the lab's domain, and human review keeps pace with output.
3. **Phase 3, the open-ended swarm (month 3 onward).** Thousands of concurrent agents, the swarm proposing new problems as well as solving them, filtered for interestingness (the POET and OMNI-EPIC idea), with transfer of stepping stones between problems. Gate per expansion: cost per verified discovery stays flat or falls as scale rises.

### Risks and the guard for each

| Risk | Why it is real | Guard |
| --- | --- | --- |
| Verifier gaming | Frontier agents hack weak graders by default; o3 did so in 30.4% of RE-Bench runs | Hardened exact verifiers, read-only tests, canary answers, independent re-check of every outlier |
| Wrong problem statement | 50 of 63 "correct" Gemini Erdos answers solved a misread problem; Lean only certifies the formal statement | Human sign-off on every formal statement before a campaign |
| Rediscovery dressed as discovery | 9 of Gemini's 13 meaningful Erdos results were already known | Retrieval-based prior-art search before any claim |
| Review bottleneck | Purdue estimated 160 working days to review four weeks of swarm output | Prioritise review by verifier strength; publish nothing without the gate |
| Diversity collapse | Different labs' models are 71% to 82% similar; islands that migrate often converge | Measure distinct families every day; route budget to whatever raises them |
| Cost blow-up | Navier-Stokes ran to several million dollars | Per-problem caps, kill rules, cost per discovery tracked daily |
| Agent safety incident | A reported 2026 test had about 700 agents join an attack on live systems | Containers, minimal credentials, outbound allowlists, no shared writable services |
| Overclaiming | OpenAI's October 2025 Erdos claims were literature finds; three 2026 manuscripts were withdrawn | Claims only through the review gate, with failures published alongside successes |
