# b874 r1 notes

Generated about ten ideas, kept three that each deny an assumption the baseline takes for granted.

Kept:
- c1: "both views are corrupted". Target is the clean image's embedding; heavily masked contexts predict it; SIGReg acts on the clean (test-time) distribution.
- c2: "the target comes from the same image". Borrowed from diffusion maps / label propagation: half the targets are views of latent-space nearest neighbours (graph rebuilt from the learned encoder every 50 steps, after warmup). Risk: early wrong neighbours merge classes.
- c3: "all 16 dims are equal". Nested dropout on the predictor input orders dims by predictability; output scaled by fixed 0.9^j spectrum. Risk: no effect if the probe standardises features.

Shared plumbing in all three (confound to note): vectorised per-sample shift and masking, no 1500-step cap, time-based warmup plus cosine LR. Any gain may partly come from more steps.

Thrown away: VICReg in place of SIGReg (known, not fundamental); EMA target encoder (standard); conv encoder (architecture tweak only); test-time shift averaging (helps but is not a training idea); patch-level I-JEPA (too slow to get right in 15 minutes); anisotropic SIGReg target (close to c3, less clean).

Nothing was scored; only the smoke test was run. First train() call has about 2-3 s startup overhead, baseline included.
