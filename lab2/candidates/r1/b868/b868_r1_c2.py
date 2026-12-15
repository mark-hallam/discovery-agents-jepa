# IDEA: Question the assumption that the 16-d probe embedding itself must be the invariant, Gaussianised space: do latent prediction and SIGReg in a 64-d projector space on top of the 16-d bottleneck, so the 16-d code keeps information the invariance objective would discard. A non-affine BatchNorm output layer plus a weak SIGReg on the bottleneck keeps it well-scaled and full-rank.
# TAGS: architecture, regularizer, objective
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

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift (up to 1 px) and per-sample drop of n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)  # (B,9,8,8)
    sel = torch.randint(0, 9, (B,), generator=gen)
    img = crops[torch.arange(B), sel]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.0)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

PROJ = 64

class BNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = Encoder(); self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    def forward(self, v): return self.bn(self.body(v))

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = BNEncoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ))
    pred = nn.Sequential(nn.Linear(PROJ, 128), nn.GELU(), nn.Linear(128, PROJ))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 1e-3, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        # one batch holding both views so BatchNorm statistics are shared
        h = enc(torch.cat([make_view(b, gen), make_view(b, gen)], 0))
        p = proj(h); pa, pb = p[:256], p[256:]
        loss_pred = F.mse_loss(pred(pa), pb) + F.mse_loss(pred(pb), pa)
        reg = (sigreg(pa, n_dirs=128) + sigreg(pb, n_dirs=128)) / 2
        loss = (1 - lam) * loss_pred + lam * reg + 0.01 * sigreg(h[:256])
        opt.zero_grad(); loss.backward(); opt.step()
    # settle BatchNorm running statistics on clean (test-distribution) inputs, labels-free
    enc.train()
    with torch.no_grad():
        enc.bn.reset_running_stats(); enc.bn.momentum = None
        enc(clean_view(Xt))
    return make_encode(enc)
