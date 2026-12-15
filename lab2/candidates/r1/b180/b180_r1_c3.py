# IDEA: Projection-head multi-view JEPA: the 16-d embedding feeds a 64-d projector, and prediction (each of 4 views predicts the mean projected latent of all views, LeJEPA-style) plus SIGReg are applied in projector space, so the 16-d code need not be exactly invariant/Gaussian and keeps more probe-useful information; a light SIGReg on the 16-d code prevents rank collapse.
# TAGS: architecture, objective, regularizer, views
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[torch.arange(B), idx]

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map over 2x2 patches; n_drop: int or (B,) tensor of per-sample drop counts
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(x, keep):
    m = up(keep)
    return torch.cat([x * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=2e-3):
    # short warmup then cosine decay, driven by elapsed-time fraction
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); PD = 64; V = 4
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PD))
    pred = nn.Sequential(nn.Linear(PD, 128), nn.GELU(), nn.Linear(128, PD))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; lam16 = 0.01; t0 = time.time(); B = 192; T = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        vs = []
        for i in range(V):
            nd = 0 if i == 0 else torch.randint(3, 9, (B,), generator=gen)   # view 0 is unmasked (test-like)
            vs.append(view(shift(b, gen), patch_keep(B, nd, gen)))
        z = enc(torch.cat(vs, 0))                      # (V*B, 16)
        h = proj(z)                                    # (V*B, 64)
        center = h.view(V, B, PD).mean(0)              # mean latent across views
        loss_pred = F.mse_loss(pred(h).view(V, B, PD), center.unsqueeze(0).expand(V, B, PD))
        reg = sum(sigreg(hv) for hv in h.view(V, B, PD)) / V
        reg16 = sum(sigreg(zv) for zv in z.view(V, B, EMB_DIM)) / V
        loss = (1 - lam) * loss_pred + lam * reg + lam16 * reg16
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
