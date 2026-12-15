# IDEA: Guillotine the JEPA (projector trick from contrastive learning): the 16-d embedding is a bottleneck, and the latent-prediction + SIGReg losses are applied in a 64-d projection above it. Everyone assumes the layer we probe must be the layer we predict; if that is false, the invariance pressure that throws away class detail lands on the projector, while the 16-d code keeps more information (only a weak SIGReg keeps it well-scaled).
# TAGS: architecture, objective, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    # Returns (view (B,128), shift index (B,) in 0..8 where 4 = no shift).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    if shift:
        s = torch.randint(0, 9, (B,), generator=gen)
    else:
        s = torch.full((B,), 4, dtype=torch.long)
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)  # (B,9,8,8)
    img = allv[torch.arange(B), s].unsqueeze(1)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1), s

class Encoder(nn.Module):
    def __init__(self, out=EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, out))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    # time-based schedule: short warmup then cosine decay, driven by elapsed fraction of the budget
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

PROJ_DIM = 64

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time(); budget = time_budget_s * 0.85
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    pred = nn.Sequential(nn.Linear(PROJ_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; lam_h = 0.02
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, 1e-3, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        va, _ = make_view(b, gen); vb, _ = make_view(b, gen)
        ha, hb = enc(va), enc(vb)                 # 16-d bottleneck: what encode() returns
        za, zb = proj(ha), proj(hb)               # 64-d space where the JEPA lives
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        reg_z = (sigreg(za, n_dirs=128) + sigreg(zb, n_dirs=128)) / 2
        reg_h = (sigreg(ha) + sigreg(hb)) / 2     # weak: keeps the bottleneck full-rank and unit-scale, no invariance
        loss = (1 - lam) * loss_pred + lam * reg_z + lam_h * reg_h
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
