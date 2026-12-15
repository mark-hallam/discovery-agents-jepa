# 02 - AI Scientists and Autonomous Lab Systems

Evidence file. Focus question: **what differentiates runs that produced real discoveries from runs that did not?**

Compiled 2026-12-13. Every claim carries an evidence label:
`[paper]` primary paper read this session, `[blog]` official org post read this session,
`[secondary]` press or third-party coverage read this session, `[my inference]` my reasoning, not a source.

Only URLs actually fetched are cited. Where a number was not stated in the source I read, the field says "no data".

---

## 1. Google / DeepMind "AI co-scientist" (Co-Scientist)

**Name, date, sources**
- AI co-scientist, Google. arXiv v1 26 Feb 2025, v2 29 Jun 2026, published in Nature 2026 (DOI 10.1038/s41586-026-10644-y). 157 pages (42 main, 115 supplementary). [paper]
- https://arxiv.org/abs/2502.18864 and https://arxiv.org/html/2502.18864

**What was discovered, validation, critiques**
- **AML drug repurposing.** Screened 2,300 approved drugs across 34 cancer types. Experts received 30 top-ranked hypotheses; 5 known-repurposing candidates were tested in vitro (Binimetinib, Pacritinib, Cerivastatin, Pravastatin, DMF). Binimetinib, Pacritinib, Cerivastatin reduced viability; Binimetinib IC50 as low as 2 nM in most AML lines. Pravastatin and DMF showed little or no effect on MOLM-13. [paper]
- **AML novel candidates.** 3 tested: Nanvuranlat, KIRA6, Leflunomide. KIRA6 IC50: KG-1a 10 nM, NOMO-1 144 nM, HL-60 870 nM, MOLM-13 1,750 nM, TK6 non-AML control 180 nM (18-fold selectivity window vs TK6 in KG-1a). Nanvuranlat and Leflunomide had limited effect on MOLM-13. [paper]
- **Combinations.** 7 synergistic combinations tested in MOLM-13 and KG-1a: mostly synergistic in MOLM-13, mixed in KG-1a. [paper]
- **Liver fibrosis.** Experts picked 3 top-ranked epigenetic targets; 2 of 3 drugs showed significant anti-fibrotic activity in human hepatic organoids without cellular toxicity. One (Vorinostat) is already FDA-approved for cancer. [paper]
- **cf-PICI / antimicrobial resistance.** Top-ranked hypothesis (cf-PICIs interact with diverse phage tails to expand host range) was generated in about **2 days** and matched a co-timed, independent unpublished study by a group including Penadés (Imperial College London, a paper co-author). [paper]
- **Critique of the cf-PICI claim**: the co-author overlap means the "unpublished Imperial work" match is not an independent blind test in the strict sense. The paper frames it as a parallel confirmation. [my inference]
- Validation ceiling: all wet-lab work is cell-line or organoid based, no in vivo or clinical data. [paper]

**Setup**
- Gemini-based multi-agent system. Agents: **Supervisor** (task queue, resource allocation), **Generation**, **Reflection**, **Ranking**, **Proximity**, **Evolution**, **Meta-review**. [paper]
- Selection: **Elo tournament**. New hypotheses start at Elo 1200. Top-ranked pairs get multi-turn scientific debate; lower-ranked pairs get single-turn pairwise comparison. [paper]
- Asynchronous task execution framework so test-time compute can be scaled. [paper]

**Scale**
- Test-time compute scaling measured across **203 research goals**, split into 10 equal time buckets. [paper]
- AML: 2,300 drugs screened, 30 hypotheses shared with experts, 8 tested in total (5 repurposing + 3 novel), ~5 of 8 showing meaningful activity. Hit rate on tested-but-expert-filtered candidates therefore roughly 60%, but this is after human selection, not a raw hypothesis hit rate. [paper] + [my inference]
- Liver fibrosis: 3 tested, 2 active (67%), again after expert selection. [paper]

**Verifier / evaluator**
- Primary internal signal: **self-play Elo from LLM debate judges**. The paper itself states Elo is auto-evaluated and not a ground-truth measure. [paper]
- External checks: expert blinded preference on 11 goals, average preference rank 2.36 of 4; novelty 3.64/5; impact 3.09/5. [paper]
- Component value measured on GPQA diamond: search tool AUC 0.643 -> 0.651; Evolution agent precision 70.9% -> 75.4%; Meta-review agent AUC 0.629 -> 0.634. These are small absolute gains. [paper]
- Final arbiter: wet lab, run by human collaborators. [paper]

**What separated successful from unsuccessful runs**
- **More test-time compute raises Elo.** Across the 203 goals in 10 time buckets, both top-10 average Elo and best Elo rose monotonically with time spent. [paper]
- **Elo beat strong single models**: significantly higher Elo than Gemini 2.0 Pro Experimental, Gemini 2.0 Flash Thinking Experimental, OpenAI o1, o3-mini-high, DeepSeek R1 on 15 expert-curated goals. Numeric Elos appear only in a figure. [paper]
- Ablations show each of search, evolution, meta-review adds a small amount of ranking quality on GPQA (numbers above). [paper]
- No data linking Elo rank to wet-lab success rate. The expert filter sits between Elo and the bench, so the causal chain "high Elo -> real hit" is untested. [my inference]

**Stated limitations**
- Open-access literature only, so paywalled prior art and negative results can be missed; propagates irreproducible source findings; inherits base-model hallucination; preliminary validation; risk of homogenized research directions. [paper]

---

## 2. Sakana AI Scientist v1 and v2

**Name, date, sources**
- The AI Scientist v2, arXiv 2504.08066 (Apr 2025). https://arxiv.org/abs/2504.08066 [paper]
- "The AI Scientist Generates its First Peer-Reviewed Scientific Publication", Sakana, Mar 2025. https://sakana.ai/ai-scientist-first-publication/ [blog]
- "The AI Scientist in Nature", Sakana, 26 Mar 2026. https://sakana.ai/ai-scientist-nature/ [blog]
- Independent evaluation: Beel et al., arXiv 2502.14297. https://arxiv.org/html/2502.14297 [paper]
- Plagiarism audit: Gupta et al., arXiv 2502.16487 (ACL 2025). https://arxiv.org/html/2502.16487v3 [paper]

**What was "discovered", validation, critiques**
- Claim: 3 fully autonomous manuscripts submitted to the ICLR 2025 **ICBINB workshop**; 1 accepted with reviewer scores 6, 7, 6 (avg 6.33), above the workshop's average human acceptance threshold and higher than 55% of human-authored submissions at that venue; ~45th percentile of submissions. Withdrawn by prior agreement. [blog]
- Heavy context: workshops typically accept 60 to 70% of submissions vs 20 to 30% for ICLR/ICML/NeurIPS main tracks; **humans chose the topic and chose which 3 papers to submit**; Sakana's own internal review concluded none of the 3 met their bar for the ICLR main track. [blog]
- Acknowledged failure modes: naive or underdeveloped ideas, weak methodological rigor, hallucinated citations (credited an LSTM to Goodfellow 2016 instead of Hochreiter and Schmidhuber 1997), duplicated appendix figures, computational experiments only. [blog]
- **Independent evaluation (Beel et al.) of v1**: 5 of 12 proposed experiments (42%) failed to run from unresolved coding errors; **all 10 generated ideas plus both seed ideas were classified as novel by the system, including well-known concepts** (micro-batching for SGD, adaptive learning rates, hybrid matrix factorization, e-fold cross-validation); median 5 references per manuscript (range 2 to 9), only 5 of 34 references (14.7%) from 2020 or later; 4 of 7 manuscripts (57%) had structural defects (missing figures, duplicated content, placeholder text); 4 of 7 (57%) contained incorrect or hallucinated numerical results; the system's own reviewer recommended rejecting all 7 of its own manuscripts. Verdict: "at best, an advanced research assistant that requires a lot of supervision". [paper]
- **Plagiarism audit (Gupta et al.)**: of 50 LLM-generated research documents assessed by 13 NLP experts, **24.0% judged plagiarized** (36.0% including unverified cases); among The AI Scientist's 10 showcased exemplars, 2 scored 5 (direct copying) and 1 scored 4. Detectors failed: Turnitin 0%, OpenScholar 0%, Semantic-Scholar-based novelty check (SSAG, the kind used inside research agents) 51.3% with Claude 3.5 Sonnet, 68.5% with GPT-4o; with oracle access to the source paper, LLM judges reach ~89%. [paper]

**Setup**
- v2: no human-authored code templates; **progressive agentic tree search** managed by a dedicated experiment manager agent; VLM feedback loop on figures; end-to-end hypothesis -> experiments -> analysis -> LaTeX manuscript. [paper]
- Automated Reviewer: ensembles 5 reviews, NeurIPS guidelines, 69% balanced accuracy, F1 above NeurIPS 2021 inter-human consistency. [blog]

**Scale and cost**
- Beel et al.: total API cost ~$42 for 7 manuscripts, roughly **$6 per manuscript**; Sakana's own ~$15 per paper judged realistic; human effort ~3.5 hours per manuscript (25 h total excluding setup); estimated 3 to 11x faster than a human researcher. [paper]
- v2 cost and model not stated in the abstract. [paper]

**Verifier / evaluator reliability**
- Automated Reviewer: 69% balanced accuracy [blog], but when Beel et al. ran it on 10 human OpenReview papers it rejected 9, including 4 that human reviewers accepted. [paper]
- Novelty check is the weakest link: it passed known ideas as novel in 12 of 12 cases [paper] and failed to detect expert-confirmed plagiarism about half the time [paper].

**What separated successful from unsuccessful runs**
- **Better base models produce better papers** as judged by the Automated Reviewer. [blog]
- **Human selection at the top of the funnel is what produced the one accepted paper**: 1 of 3 submitted, and those 3 were hand-picked from a larger pool on diversity and quality. [blog] + [my inference]
- Code execution reliability is the binding constraint, not ideation: 42% of experiments never ran. [paper]

---

## 3. FutureHouse Robin (ripasudil for dry AMD)

**Name, date, sources**
- Robin, FutureHouse. arXiv 2505.13400 (19 May 2025); blog 20 May 2025, updated 19 May 2026 saying the work was published in Nature. https://arxiv.org/html/2505.13400 [paper]; https://futurehouse.org/research-announcements/demonstrating-end-to-end-scientific-discovery-with-robin-a-multi-agent-system [blog]

**What was discovered, validation, critiques**
- Ripasudil (a ROCK inhibitor approved in Japan for glaucoma) proposed as a candidate for dry age-related macular degeneration via enhanced RPE phagocytosis. [paper]
- Validation: in vitro only, ARPE-19 cells, pHrodo bead phagocytosis assay, flow cytometry. No animal or clinical data. [paper]
- **Key discrepancy**: the Finch agent's analysis reported a **7.5-fold** increase in phagocytosis vs DMSO; the human analysis of the same data reported **1.75-fold**. The paper does not resolve this. [paper] This is the single most important caution in the file about trusting agent-reported effect sizes. [my inference]
- Follow-up RNA-seq proposed by Robin: ABCA1 upregulated ~3-fold, adjusted p = 2.13e-83, in Y-27632-treated cells. Mechanistic link to dAMD is a hypothesis, not demonstrated. [paper]
- 2026 update: validation in primary human RPE stem cells, and a new circadian-rhythm mechanism using KL001. [blog]
- Methods inconsistency: 12 samples described for alignment but 6 for differential expression, unexplained. [paper]

**Setup**
- Agents: **Crow** and **Falcon** (literature, built on PaperQA2), **Finch** (data analysis in a Jupyter notebook, built on Aviary, from BixBench). Robin itself is a Jupyter notebook. o4-mini for literature synthesis and hypothesis generation; **Claude 3.7 Sonnet as the pairwise judge**. [paper]
- Selection: LLM-judged **pairwise tournament scored with Bradley-Terry-Luce**. Full round-robin for 25 or fewer hypotheses; 300 random pairs above that. [paper]

**Scale**
- 151 papers reviewed -> 10 dAMD mechanisms -> 1 chosen (RPE phagocytosis) -> **30 drug candidates ranked** -> round 1: 5 tested; round 2: 10 more tested, including ripasudil. [paper]
- Hypotheses generated for 10 additional diseases, with **no experimental testing and no hit rates reported** for them. [paper]
- Whole project, from conceiving Robin to paper submission, ~2.5 months with a small team. [blog] Cost: no data.

**Verifier / evaluator reliability**
- Judge prompt was generated by Gemini 2.5 Pro from expert pairwise judgments. The judge matched experts on an average of **7.25 of their top 10**. Judge self-consistency **88%** on identical comparisons vs **61% for human experts**. [paper]
- This is the best-documented LLM-judge calibration number in the whole file: the judge is more self-consistent than humans and agrees with experts about 72% at the top of the list. [my inference]
- Final arbiter: human-run wet lab. Humans also picked the top 5 from the ranking and swapped pHrodo beads for the photoreceptor outer segments Robin asked for. [paper]

**What separated successful from unsuccessful runs**
- No systematic ablation. The paper does report that Finch's results **vary between runs** and depend on expert prompt engineering. [paper]
- Effectively: the hit came from a narrow, well-posed assay with a cheap readout plus human-curated shortlisting. No data on what a run without human shortlisting would have produced. [my inference]

---

## 4. Kosmos (FutureHouse / Edison Scientific)

**Name, date, sources**
- Kosmos, arXiv 2511.02824 (Nov 2025). https://arxiv.org/html/2511.02824 [paper]
- Launch post, Edison Scientific, 5 Nov 2025. https://edisonscientific.com/news/announcing-kosmos [blog]

**What was discovered, validation, critiques**
- **7 discoveries**. 3 reproduce existing findings, 4 claimed novel. [paper]
  1. Nucleotide metabolism dominant in hypothermic mouse brain (metabolomics). Reproduces an unpublished finding; top-15 metabolite fold changes closely matched the original. [paper]
  2. Absolute humidity during thermal annealing dominates perovskite solar cell efficiency, failure threshold above ~60 g/m3; DMF solvent partial pressure vs short-circuit current reported as new and later validated by the researchers. [paper] [blog]
  3. Log-normal neuronal connectivity distributions (connectomics). Preprint was public before the run; authors say the literature agent did not access it and a control run with earlier-cutoff models reproduced it. [paper]
  4. SOD2 and myocardial fibrosis via Mendelian randomization; effect sizes nearly identical to human analysis; circulating-SOD2 mechanism still awaiting wet-lab validation; an annotation error affected the miR-222 claim. [paper]
  5. SSR1 cis-regulation in Type 2 Diabetes; enrichment was weak, p = 0.042. [paper]
  6. Segmented-regression breakpoint method for temporal ordering of tau-related events in Alzheimer's proteomics; authors know of no prior biological application. [paper]
  7. Flippase loss in aging entorhinal cortex exposing phosphatidylserine "eat me" signals; validated in human single-cell data. [paper] [blog]
- **No wet-lab validation of any of the 7.** All are computational or reproductions. [my inference from the paper's own descriptions]

**Setup**
- **Structured world model** shared between a data analysis agent and a literature search agent; this is the stated differentiator vs prior systems, keeping coherence over tens of millions of tokens. [paper] [blog]
- Every report statement is traceable to specific code lines or literature passages. [paper]
- Models not named in the paper; a control run used models with an earlier training cutoff. [paper]

**Scale**
- Run length up to **12 hours**, roughly **200 agent rollouts** per run, averaging **42,000 lines of code executed** and **1,500 papers read**. Each run yields 3 or 4 reports. [paper] [blog]
- **Price: $200 per run** (200 credits at $1/credit), described as heavily discounted. [blog]
- Total number of runs performed: **no data**. Whether the 7 discoveries were cherry-picked from a larger pool: not stated. For discovery 7 they ran 35 iterations, produced reports at iterations 8 and 35, chose iteration 8 as more cohesive, and manually rewrote titles and summaries. [paper]

**Verifier / evaluator reliability**
- Expert scientists evaluated **102 statements from 3 representative reports**. Overall **79.4% accurate**, broken down: **data analysis statements 85.5% reproducible, literature statements 82.1% validated against primary sources, synthesis/interpretation statements 57.9% accurate**. [paper]
- The paper is explicit that **there is no automated way to judge whether claims are accurate, novel or significant**, so finding the valuable discoveries requires expert review. [paper]

**What separated successful from unsuccessful runs**
- **Depth scales value, roughly linearly, up to 20 cycles.** Expert-estimated research time roughly doubled from cycle 5 to cycle 20; a 20-cycle run rated ~6.14 expert-months (n=7, SD 2.49) by collaborators, and ~4.1 expert-months by the authors' own time-per-artifact estimate (n=6). Cycle-20 findings rated moderate to complete novelty. [paper] [blog]
- **Counter-signal from the same team**: they suspect deeper runs are more prone to spurious correlations and that at extremes value could decline with depth. [blog]
- **Multiple runs per objective are deliberate**: they run Kosmos several times on the same objective to sample different research avenues, because results are stochastic and runs may not converge on the same discoveries. [blog] [paper]
- Failure modes stated: goes down rabbit holes; chases statistically significant but scientifically irrelevant findings; makes excessively strong claims; invents hard-to-interpret metrics; statistical errors (pairwise KS tests in discovery 3, a colocalization pipeline failure worked around in discovery 4); annotation errors; cannot handle datasets above ~5 GB or raw images/sequencing files; cannot accept scientist input mid-run; sensitive to objective phrasing and preprocessing. [paper] [blog]

---

## 5. Edison Scientific

Spin-out from FutureHouse commercialising Kosmos. Pricing, accuracy and discovery claims are the Kosmos ones above; $200 per run with a founding subscription that locks $1/credit. [blog] No separate discovery record. [my inference]

---

## 6. Lila Sciences (green hydrogen OER catalysts)

**Name, date, sources**
- Lila Sciences, post dated 25 Sep 2026. https://www.lila.ai/news/how-an-ai-run-lab-cracked-open-green-hydrogens-catalyst-problem [blog]

**What was discovered, validation, critiques**
- **6 palladium-based oxide families** for acidic oxygen evolution reaction, on or near the Pareto front; lead candidate is palladium with small additions of other elements. Palladium had previously been dismissed for acidic OER. [blog]
- Validation: Lila's own lab, written up in an **arXiv preprint, not peer reviewed**; no independent replication mentioned. Lead candidate tested in acid for **over 1,000 hours**. Reported to perform "as admirably as ruthenium"; **no numeric overpotential or current density given, and no iridium comparison**. [blog]
- Caveats from Lila itself: not a finished technology or product; industrial-scale durability unproven; workflow not fully autonomous (humans move samples between machines); **the mechanism is unexplained, "still scratching our heads"**. [blog]

**Setup**
- In-house model combining **Bayesian models with language models**; robotic physical vapour deposition synthesising 96 catalysts in parallel; automated characterisation and accelerated OER screening in acid; results feed back and the model re-ranks. Humans check proposed materials for safety only. [blog]

**Scale**
- **2,942 oxides screened across 53 systems and 26 elements.** First campaign ~4 months (while infrastructure was being built), second campaign ~4 weeks and produced the palladium finding. Learning cycles not specified. Throughput 0.6 h per catalyst vs 10.5 h in a standard lab (17x), ~240 samples per week, >90% less human time per sample. [blog]
- Hit rate: not reported (6 families on or near the Pareto front out of 2,942 candidates, but "hit" is undefined). [blog]

**Verifier / evaluator**
- **A physical measurement**: activity and stability in an accelerated acidic OER test. This is the strongest verifier class in the file, because it cannot be talked into agreeing. [my inference]

**What separated successful from unsuccessful runs**
- The explicit contrast is campaign 1 (4 months, infrastructure-limited, no headline result) vs campaign 2 (4 weeks, headline result) once the loop was running. That points to **loop throughput, not model cleverness**, as the limiting variable. [blog] + [my inference]

---

## 7. Periodic Labs

**Name, date, sources**
- Founded May 2025, out of stealth Sep 2025. https://research.contrary.com/company/periodic-labs [secondary]

**What was discovered**
- **Nothing published as a discovery as of the 2026 report read.** No superconductor or new material attributed to Periodic Labs. Early semiconductor-industry customers and revenue reported by Mar 2026. [secondary]

**Setup**
- Founders Liam Fedus (ex-OpenAI VP research, Switch Transformer co-author) and Ekin Dogus Cubuk (led the work behind DeepMind's GNoME, which predicted 2.2M crystal structures including 380K stable candidates). 64 employees. [secondary]
- Loop: model reads literature, runs quantum-mechanical simulations to narrow candidates, **powder synthesis** (mix precursors in set ratios, heat), characterise, feed measured outcome back as training signal. Lab data including **negative results** injected via mid-training. [secondary]

**Scale / funding**
- $300M seed Sep 2025 led by a16z with DST, Nvidia, Accel, Felicis, ~$1.3B post-money; Mar 2026 Bloomberg reported talks for $500M at ~$7B, not confirmed closed as of Jun 2026. [secondary]

**Thesis worth carrying forward**
- Frontier models have largely exhausted internet text (~15T tokens for 2025-era models); physical facts exist only if someone runs the experiment; published literature is biased toward successes so models never learn the boundaries of what fails; RL needs a verifiable reward and physical experiments supply one. Cubuk: a model that cannot iterate against reality "won't discover science". [secondary]

---

## 8. Stanford Virtual Lab (nanobodies) and Virtual Biotech

**Name, date, sources**
- The Virtual Lab, Swanson, Zou et al., Nature 2025 (s41586-025-09442-9). https://www.eurekalert.org/news-releases/1092265 [secondary]; https://stanforddaily.com/2026/05/06/researchers-develop-ai-discovery/ [secondary]

**What was discovered, validation**
- **92 new nanobodies designed** for evolving SARS-CoV-2 variants. "Dozens of binders" presented; **2 showed particular promise** and bound both newer variants and the original virus, tested in John Pak's Biohub wet lab. [secondary]
- Number synthesised vs tested not stated in the sources read, so a true hit rate cannot be computed. 2 of 92 is ~2% but that is my arithmetic over designs, not over tested candidates. [my inference]
- Design phase took a few days vs weeks or months for a human team, with about **1 to 2 hours of core agent planning**. [secondary]

**Setup**
- A human creates a **Principal Investigator agent** which assembles specialist agents (biologist, chemist, machine learning) plus a **Scientific Critic agent** that injects skepticism. Agents also wrote the code for the design pipeline. Base model not named in the sources read. [secondary]
- **Human words were ~1% of all conversation**, with guidance at key moments. [secondary]

**Successor: Virtual Biotech**
- Simulates a drug-discovery organisation with **thousands of agents** coordinated by a Chief Scientist Officer agent. It independently proposed an antibody-drug conjugate design for the lung cancer target B7-H3 that Merck later reached independently. [secondary]

**Limitations stated**
- Agents lack awareness of real-world lab constraints, suggest impractical experiments, and are **too agreeable with each other**; they cannot run wet-lab work themselves. [secondary]

**What separated successful from unsuccessful runs**
- No ablation data in the sources read. The named design choice is the adversarial **Scientific Critic** role, introduced precisely because agents agree too readily. [secondary] + [my inference]

---

## 9. Biomni (Stanford)

**Name, date, sources**
- Biomni, bioRxiv 2025.05.30.656746. https://cs.stanford.edu/people/jure/pubs/biomni-biorxiv25.pdf [paper]

**What was discovered, validation**
- Not a discovery system; a general biomedical agent. Real-world runs: wearable data (458 Excel files, 30 participants; mean postprandial temperature rise 2.19 C, median 1.10 C), multi-omics integration (652 lipid, 731 metabolite, 1,470 protein features with CGM), single-cell multiome on ~336,000 nuclei in a 10-step pipeline running just over 5 hours, flagging AUTS2, ZFHX3, PBX1 and recovering known RUNX2/HHIP relationships. [paper]
- **Wet-lab validation was a single experiment**: one B2M sgRNA cloned into lentiCRISPR v2 Blast, 2 colonies sequenced, both perfect alignment. [paper]

**Setup**
- **Biomni-E1 environment**: 150 specialised tools, 105 software packages, 59 databases, mined by an LLM action-discovery agent from ~2,500 bioRxiv papers (100 per each of 25 categories) and verified by human experts. **Biomni-A1 agent**: CodeAct framework, LLM retriever selects tools, writes a numbered plan, executes Python/R/Bash and iterates on observations. Claude Sonnet 3.7 named as base-LLM baseline. [paper]

**Scale and results**
- LAB-Bench DbQA 74.4% (human expert 74.7%, ReAct+Code 40.8%), on a 12.5% subset averaged over 3 runs due to API cost. SeqQA 81.9% (human 78.8%). Humanity's Last Exam biomedical subset 17.3% on 52 questions vs 6.0% base LLM, 12.8% coding agent, 12.2% literature agent. Eight realistic tasks: average relative gain 402.3% over base LLM, 43.0% over coding agent, 20.4% over Biomni-ReAct. [paper]

**What separated better from worse configurations**
- **Tool/database environment plus retrieval is the dominant lever**: 74.4% vs 40.8% for a plain coding agent on DbQA, and ~4x relative gain over the base LLM on realistic tasks. Agent scaffold choice (A1 vs ReAct) added 20.4%. [paper] + [my inference]

---

## 10. Agent Laboratory

- arXiv 2501.04227. https://arxiv.org/abs/2501.04227 [paper]
- Takes a human-provided research idea through literature review, experimentation and report writing, producing a code repo and report. o1-preview produced the best outcomes. Claims an **84% decrease in research expenses vs prior autonomous research methods**; cost per paper not stated in the abstract. [paper]
- Human evaluation: no numeric scores in the abstract; the only reported finding is that **human feedback at each stage significantly improves overall quality**. [paper]
- This is the cleanest statement in the file that human-in-the-loop checkpoints, not autonomy, carry the quality. [my inference]

---

## 11. A-Lab (Berkeley) and its critique

**Name, date, sources**
- A-Lab, Szymanski et al., Nature 2023. Critique: "Challenges in High-Throughput Inorganic Materials Prediction and Autonomous Synthesis", Leeman, Palgrave et al., PRX Energy 3, 011002 (2024). https://par.nsf.gov/servlets/purl/10532478 [paper]

**Claim vs critique**
- A-Lab claim: 41 autonomous syntheses (43 with human intervention) of predicted new compounds in 17 days, 36 "successes" and 7 "partial successes", ~78% success rate. [paper, as restated in the critique]
- Critique's verdict: **"none of the materials produced by A-lab were new"**. Problems found with 35 of 36 claimed successes (42 of 43 overall). Only 3 materials were correctly synthesised and all 3 were already in the literature: MnAgO2, Y3In2Ga3O12, CaFe2(PO4)2O. **Corrected success rate 3/58, about 5%, vs the claimed 78%.** "The data can, in at least 40/43 cases, be interpreted with the opposite conclusion." [paper]
- Error taxonomy among the 36 claimed successes: poor Rietveld fits 18/36 (fits miss intense peaks, unreacted starting materials unaccounted for); changed structure file 8/36 (swapped to a disordered CIF from Materials Project when the ordered prediction did not fit, and the disordered version is usually already in ICSD); **no evidence for cation order 24/36**, the most common error, meaning the samples are probably the known disordered compounds; existing compounds reported as new 3/36. About two thirds of claimed successes are likely known disordered analogues. Mg3NiO4 matches the known MgO-NiO solid solution. [paper]
- Recommendations: state in what way a material is new and give evidence for that specific novelty; explicitly model compositional disorder; **never rely on goodness-of-fit statistics alone**, since "no value of Rwp or chi2 alone can ever be sufficient to conclude that a model is even approximately correct"; report compositional measurements, which are "as important as structural ones"; avoid positive hypothesis testing and ask whether a known material was made instead. "Automated Rietveld analysis of powder x-ray diffraction data is not yet reliable." [paper]

**Lesson**
- This is the canonical case of **a verifier that was automated, numerically satisfied, and wrong**. The loop ran, the robot worked, the fit statistic passed, and the novelty claim collapsed under expert re-analysis. [my inference]

---

## 12. Coscientist (Boiko, Gomes et al.)

**Name, date, sources**
- Nature 2023. https://pmc.ncbi.nlm.nih.gov/articles/PMC10733136 [paper]

**What was done, validation**
- Designed and ran Suzuki-Miyaura and Sonogashira couplings on an OT-2 liquid handler with a heater-shaker. First protocol used an incorrect heater-shaker method name; after consulting hardware documentation the agent corrected it and the revised protocol ran. Products confirmed by **GC-MS**: biphenyl at 9.53 min matching molecular ion and fragments; Sonogashira product at 12.92 min with matching molecular ion. Yields and number of runs not reported. Plates moved manually, but the authors state "no human decision-making was involved". [paper]
- Optimisation task was **not** Bayesian optimisation by the agent: GPT-4 played a yield-maximising game over two fully mapped datasets (Suzuki flow, Buchwald-Hartwig), max 20 iterations, covering 5.2% and 6.9% of the search spaces, scored by normalized maximum advantage against a Bayesian optimisation baseline. GPT-3.5 produced few usable points because it often failed to emit the required JSON. [paper]

**Setup**
- GPT-4 **Planner** issuing four commands: GOOGLE (web searcher LLM), PYTHON (sandboxed code execution in Docker), DOCUMENTATION (hardware API retrieval), EXPERIMENT (automation module). Baselines GPT-3.5, GPT-4, Claude 1.3, Falcon-40B-Instruct. [paper]

**What separated successful from unsuccessful runs**
- **Documentation retrieval was decisive**: the failing protocol became a working one only after the agent read the hardware API docs. [paper]
- **Model capability gated basic reliability**: GPT-3.5 could not hold output format well enough to participate. [paper]
- Limitations: an injected air bubble in an HPLC run shows automated quality control is needed; web-grounded synthesis planning imperfect; no reaction-database access (Reaxys, SciFinder). Dual-use concerns led to withholding full data, code and prompts. [paper]

---

## 13. ChemCrow

Not re-verified this session; no URL fetched, so no claims are recorded here beyond its existence as an LLM-plus-chemistry-tools agent in the same lineage as Coscientist. Treat as a gap to fill. [my inference]

---

## 14. AlphaEvolve (DeepMind)

**Name, date, sources**
- 14 May 2025. https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/ [blog]

**What was discovered, validation**
- Data centre scheduling heuristic for Borg recovering **~0.7% of Google's worldwide compute** on average, in production. Verilog change to a matrix-multiplication circuit integrated into an upcoming TPU. A Gemini kernel sped up **23%**, cutting Gemini training time **1%**. FlashAttention kernel up to **32.5%** faster. **4x4 complex-valued matrix multiplication in 48 scalar multiplications**, improving on Strassen 1969 for that setting. On 50+ open math problems, about **75% matched state of the art and about 20% improved on the best known**. [blog]
- Validation is the strongest kind available in software: the artefacts run in production and the math results are checkable. [my inference]

**Setup**
- Ensemble of Gemini models (Flash for breadth of ideas, Pro for depth) proposing candidate programs; **automated evaluators score them**; an evolutionary database decides which programs seed future prompts. [blog]

**The governing constraint**
- **AlphaEvolve only applies where the problem can be described as an algorithm and automatically verified.** [blog] This is the sharpest dividing line in the entire file between domains where mass agent search works and where it does not. [my inference]

---

## 15. ShinkaEvolve (Sakana) and OpenEvolve

**Name, date, sources**
- ShinkaEvolve, arXiv 2509.19349, blog 25 Sep 2025. https://sakana.ai/shinka-evolve/ [blog]. Apache 2.0 open source.

**What was discovered**
- New state of the art for the **26-circle packing problem using 150 samples**, beating AlphaEvolve's solution in 150 generations. [blog]
- AIME agent scaffold: a three-stage scaffold evolved over **75 generations** that significantly beats strong baselines and generalises to unseen years and to different underlying LLMs (no numeric scores on the blog). [blog]
- MoE load-balancing loss: after **30 generations**, beat DeepSeek's Global LBL on 7 benchmarks, reducing inefficient token routing by **5.81%** and improving average task performance by **1.73%**. [blog]

**Setup and the three sample-efficiency mechanisms**
1. **Parent sampling** balancing exploitation of good solutions with exploration.
2. **Novelty rejection filter**: compares program-text embeddings and uses an LLM novelty judge to skip minor variants **before paying for evaluation**.
3. **Bandit-based model selection**: dynamically picks the best-suited LLM from an ensemble as search progresses. [blog]

**What separated successful from unsuccessful runs**
- The blog states all three mechanisms contribute to sample efficiency and refers to the paper's ablation chart; **no numeric ablation values on the blog**. [blog]
- The headline claim is itself a run-efficiency claim: same or better result at orders of magnitude fewer evaluations. If the evaluator is expensive (wet lab, long training run), the novelty rejection filter is the mechanism that matters most. [blog] + [my inference]
- OpenEvolve: open-source reimplementation of the AlphaEvolve pattern; not verified this session, no claims recorded. [my inference]

---

## 16. Darwin Godel Machine (Sakana / UBC)

**Name, date, sources**
- arXiv 2505.22954. https://arxiv.org/html/2505.22954v3 [paper]

**What was achieved, validation**
- Self-referential coding agent that edits its own Python codebase and validates changes **empirically on benchmarks** rather than by proof. SWE-bench Verified subset **20.0% -> 50.0%**; Polyglot full benchmark **14.2% -> 30.7%**; Polyglot 50-task eval subset **14.0% -> 38.0%**. [paper]

**Setup and scale**
- Archive of all generated agents; parents chosen roughly in proportion to performance and inversely to their number of existing children, so underexplored lineages still get sampled. Frozen pretrained foundation models; the exploration process itself is not self-modifiable. **80 iterations**, one new agent per iteration, 2 parallel on SWE-bench and 4 on Polyglot. A single SWE-bench run takes about **2 weeks** with significant API cost. [paper]

**What separated successful from unsuccessful runs (the best ablation table in this file)**

| Variant | SWE-bench | Polyglot |
|---|---|---|
| DGM (full) | 50.0% | 38.0% |
| DGM without open-ended exploration | 23.0% | 14.0% |
| DGM without self-improvement | 39.0% | 28.0% |
| DGM Greedy (best-only parent selection) | 39.7% | 30.0% |

- **Keeping the archive and sampling beyond the current best is worth more than self-improvement itself**: removing open-ended exploration costs 27 points on SWE-bench, removing self-improvement costs 11, and greedy best-only parent selection costs 10.3. [paper] + [my inference]
- Safety: sandboxed execution, strict time limits, human monitoring, traceable archive. The authors state they found no evidence of harmful or malicious behaviour. An appendix covers a hallucination case study, which I could not retrieve from the pages I fetched, so **no claims recorded about objective hacking in this system**. [paper]

---

## 17. Anthropic wet lab, first discovery (2026)

**Name, date, sources**
- Reported around 18 Sep 2026. https://www.the-scientist.com/anthropic-s-secretive-ai-powered-wet-lab-breaks-cover-and-makes-first-discovery-75037 [secondary]

**What was discovered, validation**
- **Array-associated reverse transcriptases (ART)**, described as a novel enzyme system with properties reminiscent of CRISPR. **Its function is still unclear.** Described in a companion technical report, **not peer reviewed**. Six named human scientists tested the candidate proteins. Feng Zhang, quoted in Anthropic's release, called it "genuinely intriguing" and worth further investigation. [secondary]

**Scale (the most relevant data point in this file for mass-scale spawning)**
- A prompt to search a DNA sequence database for new reverse-transcriptase functions triggered a **day-long search by 950 AI agents**, amassing **over 200,000 candidate RTs**, narrowed to **20**, using about **210 million tokens**. One agent then noticed that a previously characterised RT also contained an unnoticed tandem repeat array. [secondary]
- Funnel: 200,000 -> 20 -> 1 interesting observation -> 6 humans at the bench. That is a **1 in 10,000 narrowing ratio before any human touched it**, and the physical test is still the final arbiter: "the final test" per their head of life sciences. [secondary] + [my inference]
- Caveat noted by the reporter: one reference cited for the prior RT characterisation does not obviously support the claim it is attached to. [secondary]

---

## 18. Insilico Medicine rentosertib (AI-discovered drug validated in a clinical trial)

**Name, date, sources**
- Nature Medicine, 3 Jun 2025. https://insilico.com/news/tnrecuxsc1-insilico-announces-nature-medicine [blog, company press release]

**What was discovered, validation**
- Rentosertib (ISM001-055), a **TNIK inhibitor** for idiopathic pulmonary fibrosis. Target identified by a generative AI approach, molecule designed on Insilico's Pharma.AI platform. [blog]
- **Phase IIa GENESIS-IPF**: 71 patients, 22 sites in China, double-blind placebo-controlled, 12 weeks, arms placebo / 30 mg QD / 30 mg BID / 60 mg QD. **FVC change +98.4 mL at 60 mg QD vs -20.3 mL placebo**, described as dose-dependent. P-value not given in the release. Safety comparable across arms. [blog]
- Caveats: lead investigator says sample size per arm was "relatively limited" and findings need larger cohorts; 12 weeks only; biomarker changes (COL1A1, MMP10, FAP down, IL-10 up) exploratory; two patients excluded in a sensitivity analysis; source is a company press release. [blog]
- Company-wide timeline claim: 22 candidates nominated 2021 to 2024 took 12 to 18 months on average from project start to preclinical candidate nomination vs 2.5 to 4 years traditionally. Not specific to rentosertib. [blog]
- Note: this is AI-assisted target and molecule discovery, not an autonomous agent run. It is the **furthest any AI-originated hypothesis has been validated** (human patients, peer-reviewed journal), which makes it the benchmark the agent systems above are still far from. [my inference]

---

# Cross-cutting lessons

1. **The verifier class determines whether a run can produce a real discovery.** The systems with real, durable results had a verifier that cannot be argued with: AlphaEvolve's automated evaluators and production deployment (0.7% of Google compute, 48-multiplication 4x4, ~20% of 50+ open math problems improved) [blog]; Lila's electrochemical stability test (over 1,000 hours in acid) [blog]; DGM's benchmark harness (20% -> 50% SWE-bench) [paper]. The systems whose claims collapsed had a verifier that was automated but fallible: A-Lab's automated Rietveld refinement, where the critique found problems with 35 of 36 claimed successes and a corrected success rate of about 5% against a claimed 78% [paper]. AlphaEvolve's own stated precondition, that the problem be describable as an algorithm and automatically verifiable, is the cleanest statement of this boundary [blog].

2. **LLM judges are self-consistent but not reliable, and novelty judging is the weakest function of all.** Robin's pairwise judge agreed with itself 88% of the time versus 61% for human experts, and matched experts on 7.25 of their top 10 [paper]. But the AI Scientist's novelty check passed all 12 ideas as novel, including micro-batching and adaptive learning rates [paper], and 24% of 50 LLM-generated research documents were expert-judged as plagiarised while Turnitin caught 0%, OpenScholar 0%, and the Semantic-Scholar-style check used inside research agents caught 51 to 69% [paper]. Build novelty checks as retrieval problems with oracle access (89% with the source paper in context) rather than as parametric recall (1.3 to 32.7%) [paper].

3. **Agent-reported effect sizes need an independent human recomputation.** Robin's Finch agent reported a 7.5-fold phagocytosis increase for ripasudil; the human analysis of the identical data reported 1.75-fold, unresolved in the paper [paper]. Kosmos's interpretation statements were only 57.9% accurate, versus 85.5% for reproducible data analysis and 82.1% for literature statements [paper]. The pattern is consistent: agents are decent at running the analysis and citing the source, and unreliable at saying what it means.

4. **Depth and test-time compute do raise quality, measurably, but with a suspected ceiling.** Co-Scientist's top-10 and best Elo both rose monotonically across 10 time buckets over 203 research goals [paper]. Kosmos findings scale roughly linearly in value up to 20 cycles, with expert-equivalent research time doubling from cycle 5 to cycle 20 [paper]. But Edison's own post says deeper runs are more prone to spurious correlations and value could decline at extremes [blog], and Kosmos cherry-picked iteration 8 over iteration 35 for discovery 7 as "more cohesive" [paper].

5. **Breadth of population beats depth on the current best.** DGM's ablations are the only clean numbers: removing open-ended exploration (the archive plus non-greedy parent sampling) costs 27 points on SWE-bench, removing self-improvement costs 11, and greedy best-only parent selection costs 10.3 [paper]. ShinkaEvolve reaches state of the art on 26-circle packing in 150 samples by spending its sample budget on novelty-filtered candidates rather than on refinements [blog]. For mass spawning, the design implication is to keep a diverse archive and sample underexplored lineages, not to run many copies of the current champion.

6. **Filter before you pay for evaluation.** ShinkaEvolve's novelty rejection filter kills near-duplicate programs using text embeddings plus an LLM novelty judge before the expensive evaluation runs [blog]. Anthropic's run narrowed 200,000 candidate reverse transcriptases to 20 before any human or bench time was spent, with 950 agents over roughly one day and ~210M tokens [secondary]. When the verifier is cheap, run everything; when it is a wet lab, the whole design problem is the pre-filter.

7. **Human selection sits in the middle of almost every headline result, and is usually underreported.** Co-Scientist's hit rates (about 5 of 8 AML drugs active, 2 of 3 liver fibrosis drugs active) are measured after experts chose from 30 ranked hypotheses [paper]. Sakana's one accepted workshop paper was 1 of 3 that humans picked for submission from a larger pool, at a venue accepting 60 to 70% [blog]. Robin's top 5 were human-selected from 30 ranked candidates and the assay was human-substituted [paper]. Virtual Lab's humans were only ~1% of conversation but gave guidance at key moments [secondary]. Agent Laboratory reports that human feedback at each stage significantly improves quality [paper]. No system in this file has published a raw end-to-end hit rate with the human filter removed.

8. **Rediscovery is the honest common case, and it is still useful.** 3 of Kosmos's 7 discoveries reproduce existing findings [paper]; Co-Scientist's cf-PICI result matched co-timed unpublished work by a group including a paper co-author [paper]; Virtual Biotech's B7-H3 ADC design matched Merck's independent work [secondary]. Rediscovery is the best available proxy for correctness when ground truth is withheld, so building deliberate held-out rediscovery benchmarks is the cheapest reliable evaluator available. Kosmos even ran a control with earlier-cutoff models to argue the connectomics result was not leaked [paper].

9. **Tooling and environment beat scaffold cleverness for raw task capability.** Biomni's 150 tools, 105 packages and 59 databases took LAB-Bench DbQA from 40.8% (plain coding agent) to 74.4%, about human-expert level, while the agent-scaffold change (A1 versus ReAct) added 20.4% on realistic tasks [paper]. Coscientist's failed protocol became a working one only after the agent read the hardware API documentation [paper].

10. **Nothing in the autonomous-agent column has yet reached a human patient; the one AI-originated drug that has was not agent-run.** Rentosertib reached Phase IIa with +98.4 mL FVC versus -20.3 mL placebo in 71 patients [blog], from a conventional AI target-discovery and generative-chemistry pipeline. Every agent system here stops at cell lines, organoids, computational reproduction, or an unexplained enzyme of unknown function [paper][blog][secondary]. When costing a discovery-agent programme, the realistic near-term output is a ranked, pre-filtered shortlist for a human lab, not a validated discovery.

11. **Cost anchors for planning.** Kosmos $200 per 12-hour run, ~200 rollouts, 42,000 lines of code, 1,500 papers [blog]. Sakana AI Scientist ~$6 to $15 per manuscript, with 42% of experiments failing to run [paper][blog]. DGM about 2 weeks per SWE-bench run at 80 iterations with significant API cost [paper]. Anthropic's 950-agent search ~210M tokens for one day [secondary]. Lila's throughput 0.6 h per catalyst vs 10.5 h manual, ~240 samples per week [blog]. Agent Laboratory claims an 84% cost reduction versus prior autonomous research methods [paper].

---

## Gaps to fill in a later pass

- ChemCrow: not verified this session.
- OpenEvolve: not verified this session.
- DGM appendix H hallucination and objective-hacking case study: could not retrieve.
- Kosmos: total number of runs behind the 7 discoveries, and cost per run beyond list price.
- Virtual Lab Nature paper itself (nanobodies synthesised vs tested, variant names) read only via secondary coverage.
- Lila's arXiv preprint with numeric overpotential and stability data.
- Google VERID (2026, digital twin plus wet-lab agents) seen in search results only, not verified.
