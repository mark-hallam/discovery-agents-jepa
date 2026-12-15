# IDEA: Swap the isotropic-Gaussian SIGReg for a second-moment-only regulariser (per-dimension variance hinge + off-diagonal covariance penalty) in a clean-target masked JEPA. SIGReg penalises multi-modal projections, which fights the tight class clusters a 10-shot probe needs; constraining only mean/variance/covariance prevents collapse but lets clusters form.
# TAGS: regularizer, objective, masking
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]                      # (B,8,8)

def patch_mask(B, n_drop, gen):
    # n_drop: int or (B,) tensor; drops that many of the 16 2x2 patches per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    keep = (rank >= n_drop.view(B, 1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def vc_reg(z):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss, (off ** 2).sum() / z.shape[1]

class Encoder(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.85; B = 256
    dt = 0.0
    while True:
        ts = time.time(); frac = (ts - t0) / T
        if frac >= 1 or (ts - t0) + 2 * dt > T: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(make_view(b, gen, 0))
        zc1 = enc(make_view(b, gen, torch.randint(4, 11, (B,), generator=gen)))
        zc2 = enc(make_view(b, gen, torch.randint(4, 11, (B,), generator=gen)))
        loss_pred = (F.mse_loss(pred(zc1), zt) + F.mse_loss(pred(zc2), zt)) / 2
        v, c = 0.0, 0.0
        for z, w in ((zt, 0.5), (zc1, 0.25), (zc2, 0.25)):
            vi, ci = vc_reg(z); v = v + w * vi; c = c + w * ci
        loss = loss_pred + 1.0 * v + 1.0 * c
        opt.zero_grad(); loss.backward(); opt.step(); dt = 0.9 * dt + 0.1 * (time.time() - ts) if dt else time.time() - ts
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
