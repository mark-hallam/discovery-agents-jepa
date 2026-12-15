# IDEA: Bottleneck + expander: a small conv encoder (weight sharing suits shifted digits) gives a 16-d embedding, but latent prediction and SIGReg are done in a 64-d projector space, so the anti-collapse/invariance pressure does not directly strip information from the 16-d code; a non-affine BatchNorm standardises the 16-d output for the few-shot probe.
# TAGS: architecture, objective
import time, copy, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], 0, rows, cols].reshape(B, 64)

def patch_mask(B, n_drop, gen):
    # n_drop: int or (B,) tensor; drops that many of the 16 2x2 patches per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (rank >= nd[:, None]).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def clean_input(x):
    return torch.cat([x, torch.ones_like(x)], 1)

PROJ = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU())   # 64 x 4 x 4
        self.fc = nn.Sequential(nn.Linear(64 * 16, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    def forward(self, v):
        B = v.shape[0]
        h = self.conv(v.view(B, 2, 8, 8)).reshape(B, -1)
        return self.bn(self.fc(h))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 256), nn.GELU(), nn.Linear(256, PROJ))
    pred = nn.Sequential(nn.Linear(PROJ, 128), nn.GELU(), nn.Linear(128, PROJ))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.82; B = 128
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ps = []
        for _ in range(2):
            m = patch_mask(B, 4, gen)
            ps.append(proj(enc(torch.cat([shift(b, gen) * m, m], 1))))
        pa, pb = ps
        loss_pred = F.mse_loss(pred(pa), pb) + F.mse_loss(pred(pb), pa)
        loss = (1 - lam) * loss_pred + lam * (sigreg(pa, 128) + sigreg(pb, 128)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    # refresh BN running statistics on clean inputs so eval-mode outputs are standardised
    with torch.no_grad():
        enc.bn.reset_running_stats(); enc.bn.momentum = None; enc.train()
        for i in range(0, len(Xt), 256): enc(clean_input(Xt[i:i + 256]))
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_input(x)).numpy()
    return encode
