# JEPA research published in 2025: cited catalogue

Compiled 2026-12-15. Each link below was opened (WebFetch) or returned by a web search for that exact item. Dates are first arXiv submission month unless noted. "n/s" means the opened page did not state it.

## Catalogue

| Paper | Date (YYYY-MM) | Authors / lab | Modality | Key finding (one sentence with a number where available) | Link | Code |
|---|---|---|---|---|---|---|
| ACT-JEPA: Novel JEPA for Efficient Policy Representation Learning | 2025-01 | Vujinovic, Kovacevic | Robotics, imitation learning | Jointly predicting action chunks and abstract future observations gives up to 40% better world-model understanding and up to 10% higher task success than the strongest baseline. | https://arxiv.org/abs/2501.14622v3 | n/s |
| AD-L-JEPA: JEPA for Automotive LiDAR Object Detection | 2025-01 (v2 2025-10, AAAI) | Zhu, Dong, Topollai, Sha, Choromanska (NYU) | LiDAR point clouds | Versus Occupancy-MAE it cuts GPU hours 1.9x to 2.7x and GPU memory 2.8x to 4x, and gives +2.98 mAP on ONCE with 500K pretraining frames. | https://arxiv.org/abs/2501.04969v2 | "ready to be released" (no repo on page) |
| Intuitive physics understanding emerges from self-supervised pretraining on natural videos | 2025-02 | Garrido, Ballas, Assran, Bardes, Najman, Rabbat, Dupoux, LeCun (FAIR at Meta) | Video | V-JEPA style models predicting in representation space show intuitive-physics understanding, while pixel-space video models and multimodal LLMs sit near chance; even about one week of unique video gives above-chance results. | https://arxiv.org/abs/2502.11831 | n/s |
| JEPA for RL: Investigating JEPAs for Reinforcement Learning | 2025-04 | Kenneweg, Kenneweg, Hammer (Univ. Bielefeld) | RL from pixels (Cart Pole, PPO) | JEPA embeddings work for image-based RL, best when the encoder gets both JEPA and RL gradients; collapse (batch variance below 1e-7) is prevented with a clamped variance loss plus EMA target. | https://arxiv.org/pdf/2504.16591 | n/s |
| seq-JEPA: Autoregressive Predictive Learning of Invariant-Equivariant World Models | 2025-05 (NeurIPS 2025) | Ghaemi, Muller, Bakhtiari | Images / action sequences | A sequential JEPA learns two architecturally separate representations (invariant and equivariant) without extra losses or dual predictors, and excels at path integration. | https://arxiv.org/abs/2505.03176v1 | n/s |
| V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (incl. V-JEPA 2-AC) | 2025-06 | Assran, Bardes, Fan, Garrido, ... LeCun, Rabbat, Ballas (FAIR at Meta) | Video, robotics | Pretrained on 1M+ hours of video, it reaches 77.3% top-1 on Something-Something v2 and 39.7 recall@5 on Epic-Kitchens-100 anticipation; V-JEPA 2-AC (under 62 h of Droid robot video) does zero-shot pick and place on Franka arms in two labs. | https://arxiv.org/abs/2506.09985 ; blog https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/ | https://github.com/facebookresearch/vjepa2 |
| IntPhys 2: Benchmarking Intuitive Physics Understanding in Complex Synthetic Environments | 2025-06 | Bordes, Garrido, Kao, Williams, Rabbat, Dupoux (FAIR at Meta) | Video benchmark | Violation-of-expectation test over permanence, immutability, spatio-temporal continuity and solidity: most state-of-the-art models are at chance (50%) on complex scenes while humans are near perfect. | https://arxiv.org/abs/2506.09849v1 | n/s |
| A Shortcut-aware Video-QA Benchmark for Physical Understanding via Minimal Video Pairs (MVPBench) | 2025-06 | Krojer, Komeili, Ross, Garrido, Sinha, Ballas, Assran (Meta) | Video-QA benchmark | 55K minimal-pair multiple-choice examples: humans score 92.9%, best open-source video-language model 40.2% (chance 25%). | https://ai.meta.com/research/publications/a-shortcut-aware-video-qa-benchmark-for-physical-understanding-via-minimal-video-pairs/ | n/s |
| CausalVQA: A Physically Grounded Causal Reasoning Benchmark for Video Models | 2025-06 | Foss, Evans, Mitts, Sinha, Rizvi, Kao (FAIR at Meta) | Video-QA benchmark | 1,586 items from EgoExo4D: humans 84.78% overall, best model (Gemini 2.5 Flash) 61.66%, and on reasoning questions 81.43% vs 53.46%. | https://arxiv.org/pdf/2506.09943.pdf | https://github.com/facebookresearch/CausalVQA |
| JEPA for self-supervised pretraining on polymer molecular graphs | 2025-06 (RSC Digital Discovery 2026) | Piccoli, Vogel, Weber (TU Delft) | Molecular graphs | With only 0.4% labels (192 polymers), JEPA pretraining lifts electron-affinity R2 from 0.46 to 0.65 (39.8% gain), though random forests still win at the tiniest data sizes. | https://arxiv.org/html/2506.18194v1 | https://github.com/Intelligent-molecular-systems/Polymer-JEPA |
| PEVA: Whole-Body Conditioned Egocentric Video Prediction (related, not a JEPA) | 2025-06 (NeurIPS 2025) | Bai, Tran, Bar, LeCun, Darrell, Malik (UC Berkeley, Meta) | Egocentric video + body pose | A conditional diffusion transformer (VAE latents, not JEPA) predicts first-person video from 48-D whole-body actions with coherent rollouts of about 16 s. | https://bair.berkeley.edu/blog/2025/07/01/peva/ ; https://arxiv.org/abs/2506.21552 | n/s (project page dannytran123.github.io/PEVA) |
| Audio-JEPA: JEPA for Audio Representation Learning | 2025-07 | Tuncay, Labbe, Benetos, Pellegrini (IRIT Toulouse, QMUL) | Audio | Trained in 14 h on 4 V100s on about 5,338 h of AudioSet (under one-fifth of baselines' data), it beats wav2vec 2.0 and data2vec on kNN for ESC-50 (0.140 vs 0.081 vs 0.040) but trails badly on speech tasks. | https://arxiv.org/pdf/2507.02915 | https://github.com/LudovicTuncay/Audio-JEPA |
| From Video to EEG: Adapting JEPA (EEG-VJEPA) | 2025-07 | Hojjati, Li, Hameed, Yazidi, Lind, Khadka | EEG | Treating EEG as video for V-JEPA pretraining outperforms prior state of the art on TUH Abnormal EEG classification (no figure on the abs page). | https://arxiv.org/abs/2507.03633v5 | n/s |
| Back to the Features: DINO as a Foundation for Video World Models (DINO-world) | 2025-07 | Baldassarre, Szafraniec, Terver, Khalidov, Massa, LeCun, Labatut, Seitzer, Bojanowski (Meta) | Video world model | A predictor of future frames in frozen DINOv2 latent space beats earlier models on segmentation and depth forecasting and can be fine-tuned on action trajectories for latent planning (no figures on abs page). | https://arxiv.org/abs/2507.19468v1 | n/s |
| LLM-JEPA: Large Language Models Meet JEPAs | 2025-09 (ICLR 2026) | Hai Huang (Atlassian), Yann LeCun (NYU), Randall Balestriero (Brown) | Language / code | Adding a JEPA loss between paired views (text and regex/code) lifts Llama-3.2-1B fine-tuning on NL-RX-SYNTH from 57.29% to 71.46%. | https://arxiv.org/html/2509.14252v2 | https://github.com/rbalestr-lab/llm-jepa |
| Multimodal JEPA for imaging and clinical signatures | 2025-09 | Li, Krishnan, Zuo, Still, Sandler, Maldonado, Lasko, Landman (Vanderbilt) | Chest CT + EHR | Multimodal JEPA pretraining reaches 0.905 AUC on internal 2-year lung-cancer classification vs 0.879 supervised, but only 0.724 externally. | https://arxiv.org/abs/2509.15470v1 | n/s |
| WavJEPA: Semantic learning for robust audio foundation models on raw waveforms | 2025-09 | Yuksel, Guetschel, Tangermann, van Gerven, van der Heijden | Raw audio | Claims to substantially outperform prior time-domain audio foundation models with considerably less compute (no figures on abs page). | https://arxiv.org/abs/2509.23238v3 | n/s |
| Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers (SALT) | 2025-09 | Li, Huang, Li, Malach, Susskind, Thilak, Littwin (Apple) | Video | A frozen pixel-reconstruction teacher replaces the EMA teacher: SALT ViT-L gets 74.9% SSv2 vs 68.2% for V-JEPA 2 ViT-L with about 14% fewer FLOPs (42% fewer at ViT-H). | https://arxiv.org/pdf/2509.24317 | n/s |
| Joint Embeddings Go Temporal (TS-JEPA) | 2025-09 | Ennadir, Golkar, Sarra | Time series | A JEPA for time series matches or beats state-of-the-art baselines on classification and forecasting (no figures on abs page). | https://arxiv.org/abs/2509.25449v1 | n/s |
| Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density (JEPA-SCORE) | 2025-10 | Balestriero, Ballas, Rabbat, LeCun | Theory (validated on I-JEPA, DINOv2, MetaCLIP) | The anti-collapse term provably estimates data density, so sample likelihoods can be read in closed form from the encoder Jacobian for curation and outlier detection. | https://arxiv.org/abs/2510.05949v1 | n/s |
| LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics | 2025-11 | Randall Balestriero, Yann LeCun (Brown, NYU, Meta FAIR) | Images (general SSL) | SIGReg plus a JEPA loss, in about 50 lines and one hyperparameter, reaches 79% ImageNet-1k linear probe with ViT-H/14 and trains stably across 60+ architectures. | https://arxiv.org/html/2511.08544v3 | https://github.com/rbalestr-lab/lejepa |
| JEPA as a Neural Tokenizer: Speech Representations with Density Adaptive Attention | 2025-12 | Ioannides, Constantinou, Chadha, Elkins, Pang, Shwartz-Ziv, LeCun | Speech | A JEPA-trained speech tokenizer runs at 2.5 Hz frame rate and 47.5 tokens per second. | https://arxiv.org/abs/2512.07168v1 | n/s |
| VL-JEPA: JEPA for Vision-language | 2025-12 (ICLR 2026) | Chen, Shukor, Moutakanni, Chung, Yu, Kasarla, Bang, Bolourchi, LeCun, Fung (Meta and others) | Vision-language | A 1.6B model predicting text embeddings instead of tokens uses 50% fewer trainable parameters than a matched token-space VLM and cuts decoding operations 2.85x via selective decoding. | https://arxiv.org/abs/2512.10942v1 | n/s |
| What Drives Success in Physical Planning with JEPA World Models? (JEPA-WMs) | 2025-12 | Terver, Yang, Ponce, Bardes, LeCun (Meta, NYU) | Robotics planning (sim + real) | A systematic study of architecture, objective and planner yields a JEPA world model that beats DINO-WM and V-JEPA 2-AC in navigation and manipulation (no figures on abs page). | https://arxiv.org/abs/2512.24497v1 | https://github.com/facebookresearch/jepa-wms |

Not a paper, but context: Yann LeCun announced on 2025-11-20 that he would leave Meta at the end of 2025 to found a company continuing the Advanced Machine Intelligence (AMI) programme, aimed at systems that "understand the physical world, have persistent memory, can reason, and can plan complex action sequences", with Meta as a partner (https://analyticsindiamag.com/ai-news-updates/yann-lecun-confirms-leaving-meta-to-launch-advanced-machine-intelligence/). The FT-sourced report of 2025-11-11 framed the venture around world models and noted Meta's reorganisation under Alexandr Wang's superintelligence unit and about 600 AI job cuts (https://siliconangle.com/2025/11/11/yann-lecuns-exit-highlights-tensions-metas-shifting-ai-strategy/). Neither article I opened names JEPA explicitly; the link to JEPA rests on LeCun's own published world-model programme (all the Meta/NYU papers above).

## Deep notes: V-JEPA 2, LLM-JEPA, LeJEPA

### V-JEPA 2 and V-JEPA 2-AC (Meta FAIR, arXiv 2506.09985, 2025-06-11)
Sources: https://arxiv.org/abs/2506.09985 , https://arxiv.org/html/2506.09985 , https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/

Results
- Understanding: 77.3% top-1 on Something-Something v2 (motion understanding).
- Prediction: 39.7 recall@5 on Epic-Kitchens-100 action anticipation, above previous task-specific models.
- Video QA (after aligning with an LLM at 8B scale): 84.0 on PerceptionTest and 76.9 on TempCompass (also MVP 44.5, TemporalBench 36.7, TOMATO 40.3).
- Planning: V-JEPA 2-AC, post-trained on under 62 hours of unlabelled Droid robot video (about 23k trajectories, versus Octo's 1M+ Open X-Embodiment trajectories), was deployed zero-shot on Franka arms in two labs. The Meta blog reports 65% to 80% success for pick and place of new objects in unseen environments using visual subgoals. The paper says V-JEPA 2-AC had the highest success on all tasks versus Octo (behaviour cloning) and Cosmos (7B action-conditioned video generation), each task averaged over 10 trials; the per-task table values were not in the text I could retrieve.
- Planner: cross-entropy method with receding-horizon control, actions limited to an L1 ball of radius 0.075 (about 13 cm end-effector move per step).

Compute
- Encoder scaled from ViT-L (about 300M) to ViT-g (about 1B); the blog states 1.2B parameters overall.
- Data: 1M+ hours of internet video plus 1M images, final mix VideoMix22M (22M samples).
- The paper estimates that training at 64x384x384 without progressive resolution would cost roughly 60 GPU-years, which motivated progressive-resolution training. No total GPU count is given.

Stated limitations
- Sensitivity to camera positioning (uncalibrated low-resolution monocular RGB), long-horizon planning, and reliance on image goals (section 4.3 headings); large actions are out of distribution, hence the action constraint.
- The blog says V-JEPA 2 predicts at a single time scale; Meta plans hierarchical JEPA across temporal and spatial scales and multimodal JEPA (vision, audio, touch).
- On the new physical-reasoning benchmarks humans score 85% to 95% while top models, V-JEPA 2 included, show a "notable gap".

### LLM-JEPA (Huang, LeCun, Balestriero, arXiv 2509.14252, 2025-09; ICLR 2026)
Sources: https://arxiv.org/html/2509.14252v2 , https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac818ec2da1c976b267de32f59709c69-Abstract-Conference.html

Results
- Fine-tuning Llama-3.2-1B-Instruct on NL-RX-SYNTH: 57.29 +/- 5.32% (next-token loss) vs 71.46 +/- 1.34% (LLM-JEPA).
- Pretraining from scratch on NL-RX-SYNTH: 54.38% vs 60.59% (p = 2.94e-4).
- GSM8K: Qwen3-1.7B 44.32% to 45.00%; R1-Distill-Qwen-1.5B 13.87% to 15.04% (both significant over five runs). NQ-Open 20.12% to 21.59%.
- Model families tested include Llama 3.2, Gemma 2, OpenELM, OLMo 2 and Qwen3; datasets include NL-RX, GSM8K, Spider, RottenTomatoes, Yelp, NQ-Open and HellaSwag.

Compute
- No GPU hardware is stated. The JEPA term needs extra forward passes for the second view, which the authors call "a substantial slowdown" in training (no inference cost). With loss dropout at rate alpha the per-epoch cost is (2 minus alpha) times standard fine-tuning, and comparisons are made at equal PFLOPs.

Stated limitations
- Needs datasets with natural paired "views" (for example text and code); a text data-augmentation mechanism is needed to apply it to any corpus.
- Training compute overhead is the main obstacle to adoption; the paper calls itself a first step toward JEPA-centric LLM pretraining.

### LeJEPA (Balestriero and LeCun, arXiv 2511.08544, 2025-11)
Sources: https://arxiv.org/abs/2511.08544 , https://arxiv.org/html/2511.08544v3 , https://github.com/rbalestr-lab/lejepa

Results
- Theory: an isotropic Gaussian embedding distribution minimises downstream prediction risk for linear and nonlinear probes. SIGReg enforces it cheaply with random 1D projections and the Epps-Pulley characteristic-function test, avoiding the at-least-quadratic cost of full multivariate tests.
- Simplicity: about 50 lines of code, a single trade-off hyperparameter, no stop-gradient, no teacher-student EMA, no schedulers.
- ImageNet-1k frozen linear probe: 79% with ViT-H/14.
- In-domain pretraining beats transfer from frontier models: on Galaxy10, LeJEPA ResNet-34 gets 83.28 (full fine-tune) and 78.17 (frozen) vs DINOv3 ViT-S/16 at 81.60 and 71.38.
- Stable across 60+ architectures (ResNets, ViTs, ConvNeXts, MaxViTs, Swin) and 10+ datasets; the paper cites stability up to a 1.8B ViT-g in one place and "approaching 1 billion parameters" in another (internally inconsistent).

Compute
- Not stated in the parts of the paper I could retrieve.

Stated limitations
- No explicit limitations section was found in the retrieved text. The paper notes that full multivariate normality tests are impractical in high dimension, which is why the sketched test is needed; scale claims stop around 1B to 1.8B parameters.

## Trends in 2025

- JEPA moved from representation learning to world models and planning: V-JEPA 2-AC (https://arxiv.org/abs/2506.09985), DINO-world (https://arxiv.org/abs/2507.19468v1) and the JEPA-WMs study (https://arxiv.org/abs/2512.24497v1) all plan by searching over actions in latent space rather than pixel space.
- Physical-reasoning evaluation became a first-class target, with Meta releasing IntPhys 2, MVPBench and CausalVQA alongside V-JEPA 2 and showing large human-model gaps (https://arxiv.org/abs/2506.09849v1 , https://ai.meta.com/research/publications/a-shortcut-aware-video-qa-benchmark-for-physical-understanding-via-minimal-video-pairs/ , https://arxiv.org/pdf/2506.09943.pdf), building on the February finding that latent-prediction models acquire intuitive physics (https://arxiv.org/abs/2502.11831).
- JEPA entered language: LLM-JEPA adds an embedding-prediction loss to LLM training (https://arxiv.org/html/2509.14252v2) and VL-JEPA predicts text embeddings instead of tokens (https://arxiv.org/abs/2512.10942v1).
- Removing heuristics and grounding JEPA in theory: LeJEPA drops EMA teachers and stop-gradients via SIGReg (https://arxiv.org/html/2511.08544v3), JEPA-SCORE shows the anti-collapse term estimates data density (https://arxiv.org/abs/2510.05949v1), and Apple's SALT shows a frozen teacher beats EMA with less compute (https://arxiv.org/pdf/2509.24317).
- Spread to new modalities: audio and speech (https://arxiv.org/pdf/2507.02915 , https://arxiv.org/abs/2509.23238v3 , https://arxiv.org/abs/2512.07168v1), EEG (https://arxiv.org/abs/2507.03633v5), time series (https://arxiv.org/abs/2509.25449v1), LiDAR (https://arxiv.org/abs/2501.04969v2), molecular graphs (https://arxiv.org/html/2506.18194v1), clinical CT plus EHR (https://arxiv.org/abs/2509.15470v1), and robot policies and RL (https://arxiv.org/abs/2501.14622v3 , https://arxiv.org/pdf/2504.16591).
- Efficiency is a recurring selling point: AD-L-JEPA's 1.9x to 2.7x fewer GPU hours than MAE-style pretraining, Audio-JEPA's under one-fifth data, SALT's 14% to 42% FLOP savings (links above).
- Institutional shift: LeCun announced his exit from Meta to found an AMI world-model company (https://analyticsindiamag.com/ai-news-updates/yann-lecun-confirms-leaving-meta-to-launch-advanced-machine-intelligence/), while many late-2025 JEPA papers list Brown/NYU (Balestriero) as well as Meta.

## Open problems stated by authors

- Multi-scale prediction: V-JEPA 2 predicts at one time scale; Meta names hierarchical JEPA across time and space as a next step (https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/).
- Multimodal world models using vision, audio and touch (same source).
- Robot planning robustness: camera-position sensitivity, long-horizon planning, and goals given only as images (https://arxiv.org/html/2506.09985).
- Physical and causal reasoning: models handle "what happened" but fail at counterfactual and anticipatory questions, roughly 23 points below humans on CausalVQA (https://arxiv.org/pdf/2506.09943.pdf) and near chance on IntPhys 2 (https://arxiv.org/abs/2506.09849v1).
- Views for text: LLM-JEPA needs naturally paired views and calls for a text augmentation mechanism, plus lower training overhead before full-scale pretraining (https://arxiv.org/html/2509.14252v2).
- Speech fine detail: Audio-JEPA lags on keyword spotting and speaker verification (https://arxiv.org/pdf/2507.02915).
- Small-data wins are not universal: on polymer graphs random forests still beat JEPA pretraining at the smallest label budgets (https://arxiv.org/html/2506.18194v1); the multimodal CT JEPA drops from 0.905 to 0.724 AUC on an external site (https://arxiv.org/abs/2509.15470v1).
- Collapse remains a design concern outside vision; JEPA for RL needed extra variance regularisation (https://arxiv.org/pdf/2504.16591).

## Gaps in this pass

- NeurIPS 2025 and ICLR 2026 OpenReview listings were not enumerated; only items surfaced by search (LLM-JEPA, VL-JEPA, seq-JEPA, PEVA, an "EB-JEPA" ICLR 2026 workshop entry with no abstract) were checked.
- Exact V-JEPA 2-AC per-task success tables and LeJEPA compute were not in the retrieved text.
- Point-JEPA and Graph-JEPA results returned by search were 2024 papers (v-updates in 2025) and are excluded.
