# IDEA: Asymmetric clean-target JEPA: context = heavily and variably masked view (2-10 of 16 patches dropped), target = embedding of the UNMASKED shifted image. Baseline never sees an unmasked image in training yet is probed on unmasked ones; this puts the probe input on the training distribution and makes prediction a real inference task. Time-budgeted cosine schedule.
# TAGS: masking, views, objective, optimisation
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def shift_img(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). x: (B,64) -> (B,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 8, 8)   # all 9 shifts
    k = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), k]

def patch_mask(B, n_drop, gen):
    # drop n_drop[b] of 16 2x2 patches per sample (vectorised). n_drop: int or (B,) tensor
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)          # random ranks 0..15
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (r >= nd.unsqueeze(1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift_img(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: 5% linear warm-up then cosine to 5% of base
    lr = base * frac / 0.05 if frac < 0.05 else base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - 0.05) / 0.95))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        nd = torch.randint(2, 11, (B,), generator=gen)
        zc = enc(make_view(b, gen, nd))                               # masked context
        zt = enc(full_view(shift_img(b, gen).reshape(B, 64)))         # clean target, independent shift
        loss_pred = F.mse_loss(pred(zc), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
