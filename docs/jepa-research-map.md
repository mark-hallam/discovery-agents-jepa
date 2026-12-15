# JEPA research map and where we can contribute

Dec 15, 2026 @Mark

## Summary

JEPA went from an image pretraining trick (2023) to the main recipe for cheap latent world models that plan (2026), and the best new results now train on one GPU.

JEPA (Joint Embedding Predictive Architecture) predicts the representation of a hidden part of the input, not its pixels or tokens. Yann LeCun proposed it in 2022 as the core of an agent that learns how the world works and plans in that learned space.

Three shifts define where the field stands in December 2026:

1. **Training got simple.** LeJEPA (Nov 2025) replaced the fragile teacher-student tricks with one regularizer, SIGReg, and one hyperparameter. Almost every 2026 paper builds on it.
2. **World models got small and fast.** LeWorldModel (Mar 2026) trains a 15M-parameter world model from pixels on one GPU in a few hours, scores 96% on Push-T against 92% for DINO-WM, and plans in under 1 second against 47 seconds.
3. **Hierarchy started to fix long-horizon planning.** Meta's HWM (Apr 2026) took zero-shot real-robot pick-and-place from 0% to 70%, and H-JEPA (Oct 2026) took Visual AntMaze from 18% to 73%.

The money and people have moved too. LeCun left Meta and founded AMI Labs in Paris, which raised $1.03B in March 2026. Many of the V-JEPA authors have joined it, and it says it will publish openly.

**Our three best bets**, each runnable on one or two rented GPUs for a few hundred dollars:

1. Stress-test SADL, the November 2026 fix for SIGReg collapse, where its authors never tried it: tiny embeddings, small objects and real robot data.
2. Explain why DINO features plan better than V-JEPA features, an open question Meta's own study left unanswered.
3. Build an agent-run ablation harness on Meta's EB-JEPA library, so Claude agents run dozens of careful, multi-seed experiments a week. That harness is the edge a small team has over a big lab.

## Key papers, newest first

These papers carry the story; the full index of about 100 papers, with code links, is in the notes folder. Numbers are as the authors report them.

| Date | Paper | Lab | What it showed |
| --- | --- | --- | --- |
| 2026-12 | [Short Hops, Long Plans](https://arxiv.org/pdf/2612.11606) | Tel Aviv Univ. | A training-free waypoint planner lifts LeWM on 75-step Push-T from 18% to 74% |
| 2026-12 | Scaling laws for LeVJEPA (arXiv 2612.06223) | Buettner group, AMI-linked | First JEPA scaling laws, 5.5M to 1B params; test loss predicts downstream results |
| 2026-12 | [360°-JEPA](https://deepcybo-physai.github.io/360-JEPA/) | Wuhan Univ., DeepCybo | Adapts a pretrained ViT to 360° panoramas with latent prediction alone in about 1.5 GPU-hours; DINOv3-L rotated mIoU 46.1 to 51.5. Found SIGReg did not help; code not out yet |
| 2026-11 | [SADL](https://arxiv.org/pdf/2611.21596) | Zhejiang Univ., RoboParty | One loss on the encoder output; LeWM collapse falls from 5 of 10 seeds to 0 of 10, one-epoch planning up 21 to 37 points. MIT code |
| 2026-11 | [RoboHome](https://arxiv.org/pdf/2611.37700) | RoboParty, ZJU | 20K+ whole-home Isaac Sim scenes and 60K+ robot trajectories; a data source, not a JEPA paper. Release pending |
| 2026-11 | [StepJEPA](https://arxiv.org/html/2611.40377v1) | MBZUAI | Predicting the next reasoning step in latent space: 45% GSM8K at 124M params |
| 2026-11 | [Counterfactual World Models](https://alphaxiv.org/abs/2611.24778) | Brown, AMI, NYU | Training-free "what if" readout; counterfactual R squared from about 40% to about 90%, simulation only |
| 2026-11 | [Fast-JEPA](https://arxiv.org/abs/2611.25927v1) | academic | Predicts whole action sequences at once: 96.5% across four planning tasks, 2.4x faster |
| 2026-10 | [Platonic Representation with JEPAs](https://arxiv.org/pdf/2610.39302) | Balestriero, LeCun (AMI) | A 109M text JEPA aligns with image features better than Qwen2.5-72B (0.184 vs 0.154) |
| 2026-10 | [H-JEPA](https://arxiv.org/pdf/2610.06805) | NYU, AMI, Brown | End-to-end three-level world model: Visual AntMaze 18% to 73% |
| 2026-10 | [SLIM benchmark](https://arxiv.org/abs/2610.03137) | academic | LeWM gets under 1% when only small objects move; an inverse-dynamics loss lifts it to 35% |
| 2026-10 | [Atom-JEPA](https://arxiv.org/abs/2610.08400) | DTU | JEPA pretraining on 3D atomic structures; claims state of the art on molecular property tasks |
| 2026-09 | [JEPA learns what the mask leaves unrecoverable](https://arxiv.org/pdf/2609.32481) | TU Munich | Mask shape matters more than area: 40% vs 64% ImageNet-100 at equal masked area |
| 2026-09 | [JEPA-TTT](https://arxiv.org/html/2610.00722) | Honda Research | Updating only the predictor at test time copes with changed dynamics |
| 2026-08 | [LeVJEPA](https://alphaxiv.org/abs/2608.27395) | DKFZ, Mila, AMI-linked | SIGReg video model matches V-JEPA 2 with 5.6x to 20.8x less compute |
| 2026-08 | [LpWM](https://arxiv.org/pdf/2608.22764) | NYU, AMI | Sparse latents beat dense ones for planning, up to +57 points on Push-T |
| 2026-07 | [AV-JEPA](https://icml.cc/virtual/2026/77308) | Aalto (ICML 2026) | SIGReg extended to audio plus video, no decoder or teacher |
| 2026-06 | [UR-JEPA](https://arxiv.org/abs/2606.01443) | solo author | Replaces SIGReg's Gaussian target with a manifold-shaped one; all on one GPU |
| 2026-06 | [FF-JEPA](https://arxiv.org/abs/2606.09311) | KU Leuven | Subgoal predictor plus frozen JEPA world model beats goal-image planners on long tasks |
| 2026-05 | [When does LeJEPA learn a world model?](https://arxiv.org/abs/2605.26379) | Klindt, LeCun, Balestriero | Proves LeJEPA recovers true world state, but only for Gaussian latent variables |
| 2026-05 | [JEPA audit for LLM fine-tuning](https://arxiv.org/pdf/2605.15394) | JPMorgan | 22 JEPA-style losses: no gain survives statistical correction |
| 2026-05 | [DLLM-JEPA](https://arxiv.org/abs/2606.00091) | solo author | Uses two masking rates as the two views; up to +18.7 points GSM8K on LLaDA-8B |
| 2026-04 | [HWM, hierarchical planning](https://arxiv.org/html/2604.03208) | Meta FAIR | Real Franka pick-and-place 0% flat vs 70% hierarchical |
| 2026-03 | [LeWorldModel](https://arxiv.org/pdf/2603.19312v1) | Mila, NYU, Brown | 15M-param world model from pixels on one GPU; Push-T 96% vs 92%; 48x faster planning |
| 2026-03 | [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) | Meta FAIR | Dense video features: SSv2 77.7; +20 points real-robot grasp over V-JEPA 2-AC |
| 2026-03 | [Is the reconstruction loss culprit?](https://arxiv.org/pdf/2603.14131) | SingularityNET | On a toy system, predictive autoencoders and PCA match or beat JEPA |
| 2026-02 | [Causal-JEPA](https://proceedings.mlr.press/v306/nam26c.html) | Brown, NYU (ICML 2026) | Masking whole objects forces interaction reasoning; plans with about 1% of the features |
| 2026-02 | [EB-JEPA library](https://arxiv.org/abs/2602.03604) | Meta FAIR | Single-GPU teaching library: 91% CIFAR-10 probe, 97% Two Rooms planning |
| 2026-02 | [VLA-JEPA](https://arxiv.org/abs/2602.10098) and [JEPA-VLA](https://arxiv.org/abs/2602.11832v1) | academic | JEPA video features improve robot vision-language-action policies |
| 2026-01 | [VJEPA, variational JEPA](https://arxiv.org/html/2601.14354) | Aberdeen (ICML 2026) | Predicts a distribution over futures instead of one point; toy tests only |
| 2025-12 | [JEPA world models: what drives success](https://arxiv.org/abs/2512.24497v1) | Meta FAIR | Recipe beats DINO-WM and V-JEPA 2-AC; DINO encoders plan better than V-JEPA ones |
| 2025-12 | [VL-JEPA](https://arxiv.org/abs/2512.10942) | Meta FAIR | Predicts text embeddings, not tokens: half the trainable params, 2.85x fewer decode steps |
| 2025-11 | [LeJEPA](https://arxiv.org/html/2511.08544v3) | Balestriero, LeCun | SIGReg: about 50 lines, one hyperparameter, no teacher; 79% ImageNet with ViT-H |
| 2025-10 | [JEPA-SCORE](https://arxiv.org/abs/2510.05949v1) | Meta FAIR | A trained JEPA secretly estimates data density |
| 2025-10 | [TD-JEPA](https://arxiv.org/abs/2510.00739v1) | Meta FAIR (ICLR 2026 oral) | Latent prediction for zero-shot RL; provably avoids collapse |
| 2025-09 | [LLM-JEPA](https://arxiv.org/html/2509.14252v2) | Atlassian, NYU, Brown (ICLR 2026) | JEPA loss for LLMs: Llama-3.2-1B regex task 57% to 71% |
| 2025-09 | [SALT](https://arxiv.org/pdf/2509.24317) | Apple | A frozen teacher beats V-JEPA 2's moving teacher: SSv2 74.9% vs 68.2% with less compute |
| 2025-06 | [V-JEPA 2 and V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) | Meta FAIR | 1M+ hours of video; SSv2 77.3%; zero-shot robot pick-and-place from 62 hours of robot video |
| 2025-06 | [IntPhys 2](https://arxiv.org/abs/2506.09849v1) | Meta FAIR | Physics benchmark where most models sit at chance (50%) |
| 2025-02 | [Intuitive physics from video](https://arxiv.org/abs/2502.11831) | Meta FAIR | Latent-prediction video models learn intuitive physics; pixel models do not |
| 2024-07 | [How JEPA avoids noisy features](https://arxiv.org/html/2407.03475v1) | Apple | Theory: JEPA favours predictive features over noisy high-variance ones, but only with depth |
| 2024-04 | [V-JEPA](https://arxiv.org/abs/2404.08471v1) | Meta FAIR | Feature prediction on video: K400 81.9%, SSv2 72.2% frozen |
| 2023-01 | [I-JEPA](https://arxiv.org/abs/2301.08243) | Meta FAIR (CVPR 2023) | First image JEPA: 81.1% ImageNet linear probe, beats MAE with far less compute |
| 2022-06 | [A Path Towards Autonomous Machine Intelligence](https://openreview.net/pdf?id=BZ5a1r-kVsf) | LeCun | Position paper that proposed JEPA and the world-model agent |

## Breakthroughs and trends, 2025 to 2026

The big change is that JEPA stopped being mainly a way to pretrain encoders and became a way to build world models that plan, cheaply.

1. **One regularizer replaced the bag of tricks.** Before LeJEPA, JEPAs needed a moving-average teacher, stop-gradient and careful schedules to avoid collapse. SIGReg pushes embeddings toward an isotropic Gaussian with random 1D projections, in about 50 lines and one hyperparameter, and LeJEPA shows the training loss tracks probe accuracy ([LeJEPA](https://arxiv.org/html/2511.08544v3)). In 2026 the same idea spread to video ([LeVJEPA](https://alphaxiv.org/abs/2608.27395)), audio-video ([AV-JEPA](https://icml.cc/virtual/2026/77308)) and language reasoning ([StepJEPA](https://arxiv.org/html/2611.40377v1)).
2. **World models became small enough for one GPU.** [LeWorldModel](https://arxiv.org/pdf/2603.19312v1) trains end to end from pixels with just two losses and became the base model for most later planning papers. Meta's [EB-JEPA](https://arxiv.org/abs/2602.03604) library packages image, video and planning examples that each run in a few hours on one GPU.
3. **Hierarchy is the fix for long horizons.** Flat JEPA planners collapse past short horizons: one model drops from about 92% at 25 steps to 17% at 75 ([Short Hops](https://arxiv.org/pdf/2612.11606)). Two-level planning took real-robot pick-and-place from 0% to 70% ([HWM](https://arxiv.org/html/2604.03208)), and learned three-level hierarchies quadrupled maze success ([H-JEPA](https://arxiv.org/pdf/2610.06805)).
4. **Video JEPAs reached robots.** [V-JEPA 2](https://arxiv.org/abs/2506.09985) planned zero-shot robot pick-and-place from 62 hours of robot video, and [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) added dense features worth +20 points in real grasping. Several groups now feed JEPA features into robot policies ([JEPA-VLA](https://arxiv.org/abs/2602.11832v1)).
5. **JEPA reached language, with mixed evidence.** [LLM-JEPA](https://arxiv.org/html/2509.14252v2) and [VL-JEPA](https://arxiv.org/abs/2512.10942) show gains and efficiency, and [DLLM-JEPA](https://arxiv.org/abs/2606.00091) removes the need for paired data. A careful [JPMorgan audit](https://arxiv.org/pdf/2605.15394) found no gain that survives statistical correction on one task, so this area is not settled.
6. **Theory caught up.** There are now proofs of when JEPA recovers the true world state ([Klindt et al.](https://arxiv.org/abs/2605.26379)), why latent prediction ignores noise ([Littwin et al.](https://arxiv.org/html/2407.03475v1)), and why mask shape matters ([Xie and Alanwar](https://arxiv.org/pdf/2609.32481)). Critics argue JEPA's edge over reconstruction is partly an artifact of unfair comparisons ([Potapov et al.](https://arxiv.org/pdf/2603.14131)).
7. **JEPA spread to science and other domains.** Molecules and crystals ([Atom-JEPA](https://arxiv.org/abs/2610.08400)), polymers ([Polymer JEPA](https://arxiv.org/html/2506.18194v1)), audio, EEG, time series, LiDAR and health records all have JEPA papers now. In-domain JEPA pretraining with small backbones can beat transfer from frontier encoders such as DINOv3 ([LeJEPA](https://arxiv.org/html/2511.08544v3)).

**Who drives it.** AMI Labs, LeCun's Paris company, raised $1.03B at a $3.5B valuation in March 2026, with Alexandre LeBrun as CEO, Saining Xie as chief scientist and Michael Rabbat leading world models ([TechCrunch](https://techcrunch.com/2026/03/09/yann-lecuns-ami-labs-raises-1-03-billion-to-build-world-models/)). It says it will publish openly but keeps product plans private ([TechCrunch](https://techcrunch.com/2026/09/18/world-model-companies-are-keeping-a-lot-of-secrets/)). A news aggregator lists many former Meta JEPA authors as AMI hires; we have not checked each one ([French Tech Journal](https://ami.frenchtechjournal.com/news)). Randall Balestriero at Brown co-authors most of the SIGReg line.

## Open problems

The field's own authors name these gaps; each is a place a careful small team can add something.

| Problem | Evidence | Who flagged it |
| --- | --- | --- |
| Long-horizon planning | Flat JEPA planners fall from about 92% to 17% success as Push-T horizon grows from 25 to 75 steps | [Short Hops](https://arxiv.org/pdf/2612.11606), [LeWorldModel](https://arxiv.org/pdf/2603.19312v1) |
| SIGReg's target shape | Forcing an isotropic Gaussian hurts on low-dimensional worlds (Two Rooms) and when only small objects move. SADL fixes a related failure, encoder collapse that SIGReg cannot see, but has not been tested on these cases, and 360°-JEPA found SIGReg did not help at all | [LeWorldModel](https://arxiv.org/pdf/2603.19312v1), [UR-JEPA](https://arxiv.org/abs/2606.01443), [SLIM](https://arxiv.org/abs/2610.03137) |
| Collapse on real robot data | Training on DROID collapses without an extra inverse-dynamics loss; EB-JEPA planning drops to about 1% without it | [H-JEPA](https://arxiv.org/pdf/2610.06805), [EB-JEPA](https://arxiv.org/abs/2602.03604) |
| Which encoder plans best | DINO features plan better than V-JEPA features, and bigger encoders did not help in simulation; nobody has explained why | [JEPA world models study](https://arxiv.org/abs/2512.24497v1) |
| One future only | Deterministic prediction averages over possible futures; the variational fix is tested only on toys | [VJEPA](https://arxiv.org/html/2601.14354) |
| Intuitive physics | Most models score at chance on IntPhys 2; humans are near perfect | [IntPhys 2](https://arxiv.org/abs/2506.09849v1) |
| Language JEPA | Gains need paired views and extra compute, and one audit found none that survive correction | [LLM-JEPA](https://arxiv.org/html/2509.14252v2), [JPMorgan audit](https://arxiv.org/pdf/2605.15394) |
| Label-free model selection | SIGReg loss can rank a chance-level model above a perfect one and shifts 162x under rescaling | [Limits of SIGReg, NeurIPS 2026](https://neurips.cc/virtual/2026/162774) |
| Identifiability beyond Gaussians | The proof that JEPA recovers world state holds only for Gaussian latent variables | [Klindt et al.](https://arxiv.org/abs/2605.26379) |
| Hierarchy for manipulation | H-JEPA's useful abstraction appeared in navigation but not in manipulation data; learned time strides and language goals are untried | [H-JEPA](https://arxiv.org/pdf/2610.06805) |
| Scaling laws | Video scaling laws appeared on 2026-12-04; image, language and world-model scaling laws do not exist yet | [LeVJEPA scaling, via deeplearn.org](https://deeplearn.org/arxiv/887696/scaling-laws-for-end-to-end-levjepa-pretraining:-compute--and-data-efficient-representation-learning) |
| Benchmarks are too easy | Models that solve Push-T get under 1% on small-object tasks | [SLIM](https://arxiv.org/abs/2610.03137) |

## Research directions we could take on

The best fit for us is many small, careful, well-seeded experiments run by agents, on problems the big labs named but have not closed. Costs assume rented GPUs at about USD 1 per hour (L40S or A100 class); check current prices first. Each first experiment fits in one or two GPU-days.

1. **Stress-test SADL, the new SIGReg fix, where it was never tried.**
   - Why: SADL adds one loss on the encoder output and, in its own tests, took LeWM collapse from 5 of 10 seeds to 0 of 10. It was tested only on ViT-Tiny and ViT-S, BatchNorm projectors and four simulated tasks, so an independent check on the hard cases is the fastest useful paper.
   - Needs: the open [LeWorldModel](https://github.com/lucas-maes/le-wm) (MIT) and [EB-JEPA](https://github.com/facebookresearch/eb_jepa) (Apache-2.0) code, plus SADL's code and checkpoints (MIT); Two Rooms, Push-T and the SLIM small-object tasks.
   - Cost: about USD 100 to 300.
   - First experiment: reproduce SADL's LeWM result on Two Rooms and Push-T, then sweep embedding size (8 to 256) with SIGReg alone, SIGReg plus SADL, UR-JEPA's fix and an inverse-dynamics loss. Three seeds each, about 40 one-hour runs.
2. **Explain why DINO features plan better than V-JEPA features.**
   - Why: Meta's own study found it and left it unexplained, and the answer says what video pretraining should optimize.
   - Needs: the [jepa-wms](https://github.com/facebookresearch/jepa-wms) repo and released checkpoints; frozen DINOv2, V-JEPA 2.1 ViT-B and LeVJEPA encoders.
   - Cost: about USD 200 to 600, since only small predictors are trained.
   - First experiment: train identical predictors on each frozen encoder for PointMaze and Push-T, then measure planning success next to probes for object position and segmentation.
3. **Agent-run ablation harness (our edge).**
   - Why: small-scale JEPA gains often sit inside seed noise, as the solo [UR-JEPA](https://arxiv.org/abs/2606.01443) paper admits. A harness where Claude agents propose, launch, monitor and write up multi-seed runs turns every other direction here into a pipeline.
   - Needs: EB-JEPA as the base, a job queue on rented GPUs, experiment logging, strict seed and config records.
   - Cost: mostly build time, plus USD 200 to 500 of GPU to validate.
   - First experiment: have the harness reproduce EB-JEPA's 91% CIFAR-10 and 97% Two Rooms results unattended, then run a 20-config sweep of the inverse-dynamics and SIGReg weights with a human checking the write-up.
4. **Test whether training loss can replace labelled probes.**
   - Why: LeJEPA says its loss tracks probe accuracy; a NeurIPS 2026 paper says it can fail badly. Knowing when it holds would let agents choose checkpoints without labels.
   - Needs: [LeJEPA code](https://github.com/rbalestr-lab/lejepa); CIFAR-100, ImageNet-100, Galaxy10, EuroSAT.
   - Cost: about USD 200 to 500.
   - First experiment: 40 short runs varying architecture, strength and augmentation; rank-correlate final loss with linear-probe and k-NN accuracy and report where the link breaks.
5. **Hierarchy for manipulation.**
   - Why: long-horizon manipulation is the headline open problem, and H-JEPA's useful abstraction did not appear there.
   - Needs: the [H-JEPA repo](https://github.com/kevinghst/H-JEPA) (MIT) and checkpoints; Push-T and OGBench Cube; one or two GPUs.
   - Cost: about USD 300 to 800.
   - First experiment: retrain the two-level model on Push-T with the upper level's time stride set to 2, 4, 8 and 16; probe whether the upper level drops arm jitter and keeps block pose, and measure long-horizon success.
6. **Predict more than one future.**
   - Why: deterministic JEPAs average possible futures, and the variational fix has only been shown on toys.
   - Needs: EB-JEPA's Moving MNIST and Two Rooms examples; a small mixture or diffusion head on the predictor.
   - Cost: about USD 100 to 300.
   - First experiment: make Moving MNIST bounces random and compare a single-point, a mixture-of-Gaussians and a small diffusion predictor on rollout error and planning success.
7. **In-domain JEPA for materials science, tied to Nullius.**
   - Why: LeJEPA shows small in-domain models beat frontier transfer, and JEPAs for crystals and X-ray diffraction are only just appearing ([Atom-JEPA](https://arxiv.org/abs/2610.08400)).
   - Needs: an unlabeled materials dataset of 10k to 200k structures, spectra or micrographs, plus a small labelled test set.
   - Cost: about USD 100 to 400.
   - First experiment: pretrain a LeJEPA ResNet-34 and ViT-S in-domain for 24 hours and compare with frozen DINOv3 on a property-prediction probe.
8. **Replicate Semantic Tube Prediction on broader tasks.**
   - Why: it claims LLMs match baseline accuracy with 16x less data, shown only on narrow tasks, while an audit found JEPA losses add little. An honest replication settles a live dispute.
   - Needs: the [llm-jepa repo](https://github.com/rbalestr-lab/llm-jepa) (Apache-2.0), a 1B open model with LoRA, one 80 GB GPU.
   - Cost: about USD 200 to 600.
   - First experiment: reproduce the 1/16-data result with three seeds, then run the same data sweep on GSM8K and Spider.

**Licensing.** Most Meta checkpoints are CC BY-NC 4.0, so research use only; the LeJEPA, LeWorldModel, EB-JEPA and H-JEPA code is MIT or Apache. **Speed risk.** AMI Labs, Brown and Meta publish fast in exactly these areas (H-JEPA and scaling laws both landed in Oct to Dec 2026), so a weekly arXiv check before starting each direction matters.

## Sources

Every paper above links to the page we read. Pages behind other claims:

- Meta, [V-JEPA 2 world model and benchmarks](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/)
- Meta, [MVPBench](https://ai.meta.com/research/publications/a-shortcut-aware-video-qa-benchmark-for-physical-understanding-via-minimal-video-pairs/) and [CausalVQA](https://arxiv.org/pdf/2506.09943.pdf)
- TechCrunch, [AMI Labs raises $1.03B](https://techcrunch.com/2026/03/09/yann-lecuns-ami-labs-raises-1-03-billion-to-build-world-models/) and [world-model companies keeping secrets](https://techcrunch.com/2026/09/18/world-model-companies-are-keeping-a-lot-of-secrets/)
- Wikipedia, [Advanced Machine Intelligence Labs](https://en.wikipedia.org/wiki/Advanced_Machine_Intelligence_Labs)
- Analytics India Magazine, [LeCun confirms leaving Meta](https://analyticsindiamag.com/ai-news-updates/yann-lecun-confirms-leaving-meta-to-launch-advanced-machine-intelligence/)
- Middle East AI News, [G42 and AMI Labs sign MoUs](https://www.middleeastainews.com/p/g42-ami-labs-sign-mous-on-world-models)
- Code: [eb\_jepa](https://github.com/facebookresearch/eb_jepa), [vjepa2](https://github.com/facebookresearch/vjepa2), [jepa-wms](https://github.com/facebookresearch/jepa-wms), [lejepa](https://github.com/rbalestr-lab/lejepa), [le-wm](https://github.com/lucas-maes/le-wm), [H-JEPA](https://github.com/kevinghst/H-JEPA), [llm-jepa](https://github.com/rbalestr-lab/llm-jepa), [LeVJEPA](https://raw.githubusercontent.com/MLO-lab/LeVJEPA/main/README.md)

**How to read the numbers.** Results are as each paper reports them; we reproduced none. Several pages came from stored copies dated September to December 2026. The LeVJEPA scaling-laws paper and the AMI hiring list were seen only through secondary sites, and the 2022 position paper's PDF could not be fetched, so that row rests on search results.
