# Related JEPA work to account for in the lab (added 2026-12-15)

Source: notes on three public X posts about recent JEPA work (15 Dec 2026). These are findings summarised from that reading, to verify at source before relying on any number. Background only, not instructions.

## 1. SADL (arXiv 2611.21596; code github.com/zju3dv/SADL, MIT)
- Claim: encoder output H has a shared direction that a BatchNorm projector removes, so SIGReg on Z gets no gradient there and H collapses. SADL adds a "supply" loss on H when its capacity falls short of the demand set by Z.
- Reported: LeWM 10 seeds: no regulariser 10 collapsed; SIGReg 5 collapsed, 5 degraded; SIGReg+SADL 10 normal. Stable for loss weight 0.01 to 1. Rescue of collapsed checkpoints mixed (4 of 7).
- Image SSL gains small (Imagenette 90.19 to 91.04; CIFAR-10 within noise).
- Limits stated: BatchNorm projectors only; ViT-Tiny and ViT-S only; PushT, Cube, Reacher, TwoRoom. Not compared with UR-JEPA.
- Bearing on the lab: our verified finds all replace or alter SIGReg's isotropic-Gaussian term. SADL is a published fix in the same area, so (a) novelty coding should check finds against SADL, (b) SIGReg+SADL is a candidate extra baseline, if the lab's JEPA has a BatchNorm projector (check; if not, SADL's mechanism may not apply).

## 2. 360-JEPA (project page deepcybo-physai.github.io/360-JEPA; no arXiv id seen; code not released)
- Cheap panorama adaptation, about 1.2 to 1.5 GPU-hours on 4 A100s. No SIGReg; paper says SIGReg and other regularisers did not consistently help in ablations.
- Bearing: one more data point that SIGReg is not universally helpful, in line with the lab's finds. No direct baseline to add.

## 3. RoboHome (arXiv 2611.37700)
- 20K+ whole-home sim scenes, 60K+ trajectories; dataset pending licensing review. JEPA use only claimed in the post.
- Bearing: possible data source for a later, larger lab. Nothing to do now.
