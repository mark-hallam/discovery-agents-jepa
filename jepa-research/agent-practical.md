# JEPA research for a small team: practical assessment

Prepared 2026-12-15. Scope: what one person plus Claude-orchestrated coding agents, 1 to 8 rented GPUs and a few thousand dollars can do in original JEPA (Joint Embedding Predictive Architecture) research.

Method notes:
- GitHub REST via `gh api` was refused for every repo in this session (HTTP 403, "GitHub access to this repository is not enabled for this session"). Stars and licenses below come from fetching the GitHub pages themselves. Those pages were served as stored copies (retrieval dates between Sept and Dec 2026) and did not show commit dates, so the "Last push" column gives the snapshot date or the latest known event instead of a true last-push date.
- Cost estimates assume typical rental prices of roughly USD 1 per GPU-hour for an L40S or A100 class card and roughly USD 2 to 3 for an H100. These are assumptions, not quotes. Check current prices before budgeting.

## Bottom line

JEPA research at small scale is far more tractable in late 2026 than it was in 2023. Three things changed:
1. **LeJEPA / SIGReg** (Nov 2025) replaced the fragile EMA teacher, stop-gradient and schedule tricks with one regularizer and one hyperparameter. Stable training of small models no longer needs tuning expertise.
2. **Official small-compute code exists**: Meta's EB-JEPA library (single GPU, a few hours per example), LeWorldModel (15M params, one L40S, a few hours), the LeVJEPA notebook (ViT-Tiny on one RTX 5080 in 12 hours) and the H-JEPA and JEPA-WMs repos with released checkpoints.
3. **Cheap, label-free evaluation**: LeJEPA reports that its training loss tracks linear-probe accuracy, and planning-success benchmarks on toy environments (Two Rooms, Push-T, PointMaze) run on one GPU.

The frontier work (V-JEPA 2 at ViT-g scale, scaling laws on 170k hours of video, robot deployment) is out of reach, but most open questions can be studied on toy and mid-size settings first, which is exactly how the recent papers did it.

## Code and checkpoints

| Repo | What | License | Last push (see note) | Stars | Compute noted | Link |
|---|---|---|---|---|---|---|
| facebookresearch/ijepa | Original I-JEPA (CVPR 2023), image JEPA | Not named on repo page (LICENSE file). HF checkpoint is CC BY-NC 4.0 | Archived by owner 2024-08-01 | 3.5k | ViT-H/14 recipe on 16 A100 80GB, batch 2048. No small configs | https://github.com/facebookresearch/ijepa |
| facebookresearch/jepa | V-JEPA (video), 2024 | Not named on repo page (LICENSE file) | Not archived; snapshot 2026-11 | 4.2k | Single or multi-GPU pretraining possible; reproduction needs SLURM cluster | https://github.com/facebookresearch/jepa |
| facebookresearch/vjepa2 | V-JEPA 2, V-JEPA 2-AC (action-conditioned), V-JEPA 2.1 (released 2026-03-16) | MIT (a few files Apache-2.0) | Snapshot 2026-09 | 4.7k | Local pretraining runs with `--devices cuda:0`; no GPU sizing given; full recipes are SLURM | https://github.com/facebookresearch/vjepa2 |
| facebookresearch/eb_jepa | EB-JEPA: lightweight educational library (image JEPA on CIFAR-10, video JEPA on Moving MNIST, action-conditioned planning in Two Rooms) | Apache-2.0 | Snapshot 2026-10 | 795 | "Up to a few hours on a single GPU" per example; defaults tuned for H100, smaller batch on A100/V100 | https://github.com/facebookresearch/eb_jepa |
| rbalestr-lab/lejepa | LeJEPA: SIGReg loss (about 50 lines core), pretraining skeleton on stable_pretraining | Not named on page (LICENSE file) | Snapshot 2026-10 | 1.4k | No GPU spec stated; MINIMAL.md has a working ViT/ImageNet example | https://github.com/rbalestr-lab/lejepa |
| lucas-maes/le-wm | LeWorldModel: end-to-end JEPA world model from pixels with SIGReg | MIT | Snapshot 2026-10 | 4.6k | About 15M params, single GPU (L40S per paper), a few hours | https://github.com/lucas-maes/le-wm |
| MLO-lab/LeVJEPA | LeJEPA objective applied to video (no EMA, no predictor) | MIT code; `module.py` and weights CC BY-NC 4.0 | Snapshot 2026-10 | n/a (README read via raw file) | Full recipe 16 GPUs (or 8 with grad accumulation); ViT-Tiny in 12 h on one RTX 5080 16GB; tiny-model workshop notebook runs on GPU, MPS or CPU | https://raw.githubusercontent.com/MLO-lab/LeVJEPA/main/README.md |
| facebookresearch/jepa-wms | JEPA world models for planning, with DINO-WM and V-JEPA-2-AC baselines and checkpoints (Metaworld, Push-T, PointMaze, Wall, DROID, RoboCasa) | CC BY-NC 4.0 | Snapshot 2026-10 | 505 | Single-GPU via `--debug`; full runs SLURM; raw DROID 5.6 to 8.7 TB | https://github.com/facebookresearch/jepa-wms |
| kevinghst/H-JEPA | Hierarchical JEPA world models (arXiv 2610.06805) | MIT | Snapshot 2026-10 | 194 | DROID training 2 GPUs x batch 128; simulation sweep 84 runs; DROID train set 91 GB; eval needs only checkpoints | https://github.com/kevinghst/H-JEPA |
| rbalestr-lab/llm-jepa | LLM-JEPA fine-tuning and Semantic Tube Prediction (`stp.py`), LoRA support | Apache-2.0 | Snapshot 2026-10 | 345 | 8B-model scripts target H200s; 1B-scale runs are the paper's main setting | https://github.com/rbalestr-lab/llm-jepa |

Hugging Face checkpoints (opened or returned by search):
- I-JEPA ViT-H/14 IN-1k: `facebook/ijepa_vith14_1k`, CC BY-NC 4.0, loadable with `transformers` `AutoModel` (https://huggingface.co/facebook/ijepa_vith14_1k/blame/main/README.md). Transformers docs: https://huggingface.co/docs/transformers/model_doc/ijepa
- V-JEPA 2: `facebook/vjepa2-vitl-fpc64-256`, `-vith-`, `-vitg-` (256 and 384 px), listed in the vjepa2 README. V-JEPA 2.1 adds ViT-B/16 (80M), L, g and G (2B) via torch hub.
- V-JEPA 2-AC: `vjepa2-ac-vitg.pt` (via torch hub `vjepa2_ac_vit_giant`).
- Licensing caution: most Meta weights are CC BY-NC 4.0 (non-commercial). Fine for research; a problem for commercial use. LeJEPA-family code, EB-JEPA, LeWM and H-JEPA code are permissive (MIT or Apache).

Other minimal implementations returned by search but not opened: https://github.com/LumenPallidium/jepa, https://github.com/keon/jepa/wiki. An ONNX export (https://huggingface.co/onnx-community/ijepa_vith14_1k) and a GGUF port for "jepa.cpp" (https://huggingface.co/jepacpp/ijepa_vith14_1k-GGUF) also appeared in search.

## Small-compute evidence

- **EB-JEPA** (Terver, Balestriero, ..., LeCun, Bar, arXiv 2602.03604): each example trains on one GPU in a few hours. CIFAR-10 linear probe 91.02% with SIGReg and 90.12% with VICReg. Two Rooms planning 97% plus or minus 2% (MPPI, cumulative cost); removing the inverse-dynamics loss collapses success to about 1%. https://arxiv.org/html/2602.03604
- **LeJEPA** (Balestriero and LeCun, arXiv 2511.08544): one trade-off hyperparameter, no schedulers, no stop-gradient or teacher, linear time and memory, about 50 lines; stable across 60+ architectures and 10+ datasets; ViT-H/14 79% IN-1k linear probe. Training loss "exhibits strong correlation with downstream linear probe performance" (label-free model selection). In-domain pretraining on Galaxy10 with small backbones (ResNet-34, ConvNeXt-V2 Nano) beats DINOv2/DINOv3 ViT-S transfer on frozen full-data probes (78.17 and 76.52 vs 67.62 and 71.38). https://arxiv.org/abs/2511.08544 and https://arxiv.org/html/2511.08544v3
- **LeWorldModel** (Maes, Le Lidec, Scieur, LeCun, Balestriero, arXiv 2603.19312): 15M params (5M encoder, 10M predictor), trained and planned on one L40S in a few hours; planning under 1 s vs about 47 s for DINO-WM; SIGReg with 1024 projections, lambda 0.1. https://arxiv.org/pdf/2603.19312v1
- **LeVJEPA**: ViT-Tiny trained 12 h on one RTX 5080 (16 GB), batch 128 under 8 GB; a workshop notebook trains a tiny model on a few minutes of video on CPU, MPS or GPU. https://raw.githubusercontent.com/MLO-lab/LeVJEPA/main/README.md
- **UR-JEPA** (Le, arXiv 2606.01443): a one-author paper replacing SIGReg's Gaussian target, run entirely on one H100 or A100-40GB at about 3.3 to 3.5 h per seed on ImageNet-10 (ResNet-18), Galaxy10, EuroSAT, ImageNet-100 (ViT-S). Shows a solo researcher can publish a JEPA regularizer study on this budget; also shows the pitfall (several gains within seed noise). https://arxiv.org/html/2606.01443v1
- **I-JEPA data-efficiency thesis** (TU Delft): I-JEPA on 16k to 64k-image Tiny ImageNet subsets, CIFAR-10 linear probe; predictor depth matters by data size, and a plateau at the largest split looks partly like a training-dynamics issue. https://repository.tudelft.nl/record/uuid:34c9347e-f34d-4def-a93b-1ce9cb0ee669
- **Intuitive physics from small models** (Garrido et al., arXiv 2502.11831): V-JEPA reaches 98% on IntPhys pairwise; a 115M-param encoder exceeds 85%; training on 128 hours of unique video keeps accuracy above 70% on all properties. Pixel-prediction models and MLLMs were near untrained baselines. https://arxiv.org/html/2502.11831v1
- **JEPA world-model planning study** (Terver, Yang, Ponce, Bardes, LeCun, arXiv 2512.24497): larger encoders and predictors did not help on simulated tasks; proprioception helps; CEM with L2 is the best planner; checkpoints released. Means simulation-scale world-model research is not compute-bound. https://arxiv.org/html/2512.24497v2
- **H-JEPA** (Zhang, Terver, Rabbat, LeCun, Balestriero, arXiv 2610.06805): three-level hierarchy raises Visual AntMaze success from 18% to 73% with less planner compute; repo shows a 2-GPU DROID recipe. https://hyper.ai/en/papers/2610.06805 and https://github.com/kevinghst/H-JEPA
- **LLM-JEPA at 1B scale** (arXiv 2509.14252, ICLR 2026): fine-tunes Llama-3.2-1B, gemma-2-2b, OpenELM-1.1B, OLMo-2-1B; costs one to two extra forward passes; loss-dropout reduces overhead. **Semantic Tube Prediction** (Huang, LeCun, Balestriero, arXiv 2602.22617) claims matching baseline accuracy with 16x less data on NL-RX-SYNTH at negligible overhead. Both are single-node experiments. https://arxiv.org/html/2509.14252v2 and https://arxiv.org/html/2602.22617

Cheap evaluation protocols available: linear probe and k-NN on frozen features (CIFAR-10/100, ImageNet-10/100, Galaxy10, EuroSAT), attentive probes (V-JEPA ships probe checkpoints for K400, SSv2, IN-1k, Places205, iNat21), label-free training-loss model selection (LeJEPA), violation-of-expectation physics tests (IntPhys, GRASP, InfLevel, IntPhys 2), and planning success on Two Rooms, Push-T, PointMaze, Wall, Reacher, OGBench Cube.

## Open problems and critiques

- **Collapse is "solved" only by regularizer choice, and the choice of target is open.** SIGReg forces an isotropic Gaussian; LeWM reports it underperforms in low intrinsic-dimension environments (Two Rooms) because matching a high-dimensional Gaussian is hard, and performance drops sharply at lambda 0.5 (https://arxiv.org/pdf/2603.19312v1). UR-JEPA argues for a manifold-shaped target instead (https://arxiv.org/html/2606.01443v1). H-JEPA needed an inverse-dynamics term to stop "slow-feature collapse" on DROID (https://hyper.ai/en/papers/2610.06805), and EB-JEPA planning collapses to about 1% without it (https://arxiv.org/html/2602.03604).
- **Short planning horizons.** V-JEPA 2 paper: "autoregressive prediction suffers from error accumulation" and action trajectories grow exponentially with horizon; it also flags camera-position sensitivity (camera chosen "by manual trial and error") and the need for language rather than image goals (https://arxiv.org/html/2506.09985v1). LeWM names short horizons as the main limitation and points to hierarchy (https://arxiv.org/pdf/2603.19312v1).
- **H-JEPA is no longer unbuilt, but early.** The Oct 2026 H-JEPA paper is the first end-to-end hierarchical JEPA world model with code; selective abstraction appeared in navigation but not in manipulation datasets. FF-JEPA (KU Leuven, arXiv 2606.09311) instead uses a task-conditioned subgoal predictor and beats HWM on long-horizon tasks, but code is "to be released" and only two seeds were run (https://arxiv.org/html/2606.09311). Hierarchy for manipulation, learned temporal strides and language-conditioned top levels are open.
- **Encoder choice for planning.** DINO-family encoders beat V-JEPA encoders for planning in the JEPA-WMs study, and bigger models did not help in simulation (https://arxiv.org/html/2512.24497v2). Why video-JEPA features plan worse is unexplained.
- **Scaling laws only just appeared.** LeVJEPA scaling laws (5.5M to 1.01B params, about 170k hours of video, arXiv 2612.06223, posted 2026-12-04) find test loss predicts downstream performance and compute-optimal data grows roughly with the square root of model size; no code link was listed (https://deeplearn.org/arxiv/887696/scaling-laws-for-end-to-end-levjepa-pretraining:-compute--and-data-efficient-representation-learning). Image-JEPA, language-JEPA and world-model scaling laws remain open.
- **Physical reasoning gap.** IntPhys 2: "most models performing at chance levels (50%)" while humans are near-perfect (https://arxiv.org/abs/2506.09849). Meta's benchmark release adds MVPBench and CausalVQA, with humans at 85% to 95% and a "notable gap" for models; CausalVQA counterfactual and anticipation questions are hardest (https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/).
- **Deterministic prediction cannot represent multimodal futures.** VJEPA (variational JEPA, arXiv 2601.14354) argues deterministic regression "masks probabilistic semantics"; so far only toy linear experiments (https://arxiv.org/html/2601.14354v1).
- **Is the latent loss really better than reconstruction?** Potapov et al. (arXiv 2603.14131) show on a linear "TV-series" testbed that autoencoder failures stem largely from objective asymmetries, a PCA baseline beats JEPA at high noise, collapse prevention via training procedure "looks like a hack", and gated predictive autoencoders match or beat JEPA; toy scope only (https://arxiv.org/pdf/2603.14131). Theory on why JEPA prefers high-influence features: Littwin et al., NeurIPS 2024 (https://arxiv.org/html/2407.03475v1).
- **Language JEPA needs paired views.** LLM-JEPA depends on datasets with natural paired views (text and code) and costs extra forward passes; authors call it a "first step" (https://arxiv.org/html/2509.14252v2). STP removes the views requirement but is so far shown on narrow tasks (https://arxiv.org/html/2602.22617). VL-JEPA (1.6B, Dec 2025) shows 50% fewer trainable params than a token-space VLM with selective decoding, no code link on the abstract page (https://arxiv.org/abs/2512.10942).
- **Context and direction.** LeCun's AMI Labs (Paris, launched Jan 2026) is building JEPA world models and LeCun publicly advocates open research (https://www.technologyreview.com/2026/01/22/1131661/yann-lecuns-new-venture-ami-labs/amp/). Expect a fast stream of papers from AMI, Brown (Balestriero) and Meta FAIR, which raises the bar for novelty but also supplies code.


## Candidate research directions for a small team

Costs assume about USD 1 per GPU-hour (L40S/A100) unless noted. Each "first experiment" fits in one or two GPU-days.

1. **SIGReg target mismatch in low-dimensional worlds.**
   - Why: LeWM underperforms on Two Rooms, attributed to forcing a high-dimensional Gaussian on low intrinsic-dimension data. A target matched to intrinsic dimension could fix a known failure.
   - Needs: le-wm and eb_jepa code; intrinsic-dimension estimators; Two Rooms, Push-T, Reacher.
   - Cost: about USD 100 to 300.
   - First experiment: on Two Rooms, sweep embedding dimension (8 to 256) and SIGReg lambda, plus a variant applying SIGReg only to the top-k PCA subspace; 3 seeds each; report planning success vs PLDM and DINO-WM numbers from the paper. About 30 runs of 1 to 2 h on one GPU.

2. **Label-free model selection, tested properly.**
   - Why: LeJEPA claims training loss predicts linear-probe accuracy. If it holds across datasets and architectures, it removes the probe from the inner loop, which is a big win for agent-driven sweeps.
   - Needs: lejepa plus stable_pretraining; CIFAR-100, ImageNet-100, Galaxy10, EuroSAT.
   - Cost: about USD 200 to 500.
   - First experiment: 40 short runs (ResNet-18 and ViT-Tiny, varied lambda, LR, augmentations) on ImageNet-100 at low resolution, logging final SIGReg and prediction losses, then rank-correlate with k-NN and linear-probe accuracy. Report where the correlation breaks.

3. **Hierarchical JEPA for manipulation.**
   - Why: H-JEPA found selective abstraction in navigation but not manipulation; long-horizon manipulation is the headline open problem.
   - Needs: H-JEPA repo and checkpoints; Push-T and OGBench Cube; 1 to 2 GPUs.
   - Cost: about USD 300 to 800.
   - First experiment: retrain the two-level H-JEPA on Push-T with the upper level's temporal stride swept (2, 4, 8, 16) and the inverse-dynamics weight swept; measure whether the upper latent discards end-effector jitter (probe for velocity vs block pose) and planning success at long horizons.

4. **Why do DINO features plan better than V-JEPA features?**
   - Why: an unexplained result in the JEPA-WMs study, with direct implications for what video-JEPA pretraining should optimize.
   - Needs: jepa-wms repo and released checkpoints; frozen DINOv2/v3 and V-JEPA 2 or 2.1 ViT-B/L encoders.
   - Cost: about USD 200 to 600 (frozen encoders, only predictors trained).
   - First experiment: on PointMaze and Push-T, train identical predictors on frozen DINOv2-B, V-JEPA 2.1 ViT-B and a LeVJEPA ViT-S; measure planning success plus linear probes for object position and segmentation quality, to test the paper's fine-grained segmentation hypothesis.

5. **Stochastic latent prediction for multimodal futures.**
   - Why: deterministic JEPAs average over futures; VJEPA proposed a variational fix but only on linear toys.
   - Needs: eb_jepa video example (Moving MNIST) and Two Rooms; a small mixture-density or diffusion head on the predictor.
   - Cost: about USD 100 to 300.
   - First experiment: make Moving MNIST stochastic (random bounces) and compare deterministic vs mixture-of-Gaussians vs small latent-diffusion predictors on rollout error and on planning success in Two Rooms with random doors.

6. **Cheap intuitive-physics probes for small JEPAs.**
   - Why: IntPhys 2 sits at chance for current models, while V-JEPA did well on easier benchmarks with small encoders and 128 hours of video. Mapping which training choices move IntPhys 2 is open and needs no big model.
   - Needs: IntPhys, IntPhys 2, GRASP data; LeVJEPA ViT-Tiny/S recipe or V-JEPA 2.1 ViT-B checkpoint.
   - Cost: about USD 300 to 1,000.
   - First experiment: evaluate released V-JEPA 2.1 ViT-B and a LeVJEPA ViT-Tiny with the surprise-based violation-of-expectation protocol on IntPhys 2 by principle (permanence, immutability, continuity, solidity), then fine-tune on synthetic physics video for 12 h and re-test.

7. **Semantic Tube Prediction beyond NL-RX.**
   - Why: STP claims 16x data efficiency at negligible cost, shown on narrow tasks. Independent replication on broader tasks is valuable and cheap at 1B scale.
   - Needs: llm-jepa repo (`stp.py`), Llama-3.2-1B or OLMo-2-1B, LoRA; GSM8K, Spider, a code dataset.
   - Cost: about USD 200 to 600 (one 80 GB GPU).
   - First experiment: replicate the NL-RX-SYNTH 1/16 data result with 3 seeds, then run the same data-fraction sweep on GSM8K and Spider. Report where the gain holds and where it disappears.

8. **JEPA for a niche in-domain dataset (applied).**
   - Why: LeJEPA shows in-domain pretraining with small backbones beats frontier transfer on Galaxy10. Many domains (medical, remote sensing, materials microscopy, which ties to the Nullius project) lack good encoders.
   - Needs: lejepa; a domain dataset of 10k to 200k unlabeled images with a small labeled eval set.
   - Cost: about USD 100 to 400.
   - First experiment: LeJEPA ResNet-34 and ViT-S pretrained in-domain for 24 h vs frozen DINOv3 ViT-S, compared by 1-shot and full linear probes on the domain task.

9. **Agent-driven JEPA ablation harness (meta-direction).**
   - Why: the sweet spot for this team is breadth: many cheap, well-logged ablations. A harness where Claude agents propose, launch, monitor and write up runs turns ideas 1 to 8 into a pipeline.
   - Needs: eb_jepa as substrate; a job queue on rented GPUs; W&B or similar logging; strict seed and config hygiene.
   - Cost: mostly engineering time; USD 200 to 500 of GPU to validate.
   - First experiment: have the harness reproduce EB-JEPA's CIFAR-10 91% and Two Rooms 97% numbers unattended, then autonomously run a 20-config ablation of the inverse-dynamics weight and SIGReg lambda, with a human checking the write-up.

10. **Planner robustness in JEPA world models.**
    - Why: gradient planners fail on contact-rich tasks and CEM is slow; LeWM is fast enough to make planner research cheap.
    - Needs: le-wm and jepa-wms; Push-T, OGBench Cube.
    - Cost: about USD 100 to 300.
    - First experiment: on a trained LeWM, compare CEM, MPPI, Nevergrad and a hybrid "CEM init then gradient refine" on success vs wall-clock per plan, across horizons 5 to 50.

## Risks for a small team

- Novelty pressure: AMI Labs, Brown and Meta FAIR publish fast in exactly these directions (for example H-JEPA and scaling laws both landed in Oct to Dec 2026). Check arXiv weekly and favour replication-with-a-twist and applied in-domain work.
- Seed noise: small-scale gains often sit within noise (UR-JEPA flagged this itself). Budget 3 to 5 seeds per claim.
- Non-commercial weights: Meta checkpoints and parts of LeVJEPA are CC BY-NC 4.0.
