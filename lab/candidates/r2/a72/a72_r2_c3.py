# IDEA: Ordered latent for a clean-target JEPA: each dim's latent-prediction error is normalised by its target variance (1-R^2, so collapse can't dodge it) and weighted by a fixed decaying importance s_i^2 (s: 1.0 -> 0.3, like a PCA spectrum), with encode() returning z*s; leading dims must hold the most view-invariant factors and get emphasised for the few-shot probe, rather than SIGReg's isotropy giving noisy factors equal footing.
# TAGS: objective, regularizer
import time, copy, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def patch_mask(B, drop, gen):
    # per-sample: drop `drop` of 16 2x2 patches (drop may be a (B,) tensor). Returns (B, 8, 8).
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(drop): drop = torch.full((B,), int(drop))
    keep = (rank >= drop[:, None]).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)

def shift_imgs(x, gen):
    # per-sample random integer shift by up to 1 pixel, zero fill. Returns (B, 8, 8).
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (2, B), generator=gen)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols]

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

# Ordered (anisotropic) latent: per-dim importance s_i decays geometrically from 1.0 to 0.3, roughly the std
# spread of the top-16 principal components of digit images. SIGReg keeps z isotropic (all dims alive), the
# prediction loss on dim i is weighted by s_i^2, and encode() returns z * s (a fixed constant, not fitted to data).
PRIOR_STD = torch.exp(torch.linspace(0.0, math.log(0.3), EMB_DIM))
PRED_W = PRIOR_STD ** 2 / (PRIOR_STD ** 2).mean()

def make_context(b, gen):
    B = b.shape[0]
    img = shift_imgs(b, gen)
    drop = torch.randint(2, 7, (B,), generator=gen)
    m = patch_mask(B, drop, gen)
    return torch.cat([(img * m).reshape(B, 64), m.reshape(B, 64)], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05
    budget = time_budget_s * 0.85; steps = 0
    while time.time() - t0 < budget:
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zt = enc(clean_view(b))
        zc = enc(make_context(b, gen))
        # Leading dims pay full price for prediction error, trailing dims little: the encoder must put its most
        # predictable, view-invariant factors in the leading dims and may keep finer, less invariant detail in the tail.
        # Per-dim error is normalised by that dim's target variance (scale-invariant, 1 - R^2 style), so weighting
        # can not be dodged by shrinking a heavily weighted dim towards a constant.
        err = ((pred(zc) - zt) ** 2).mean(0) / (zt.var(0) + 1e-4)
        loss_pred = (PRED_W * err).mean()
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return (enc(clean_view(x)) * PRIOR_STD).numpy()
    return encode
