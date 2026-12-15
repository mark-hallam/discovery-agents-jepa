# IDEA: Assumption questioned: "the space where prediction and SIGReg happen must be the 16-d space that gets probed". Here the 16-d embedding is a bottleneck that feeds a 64-d projector; latent prediction and the isotropic-Gaussian regulariser live in the 64-d space, so the probed 16-d code is not forced to be a structureless Gaussian and can keep cluster geometry (only a non-affine BatchNorm keeps its scale sane).
# TAGS: architecture, regularizer, predictor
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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    r = (d[:, 0:1] + _AR)[:, :, None]; c = (d[:, 1:2] + _AR)[:, None, :]
    img = img[torch.arange(B)[:, None, None], r, c]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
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

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: short warmup then cosine decay over the wall-clock budget
    lr = base * min(1.0, frac / 0.03) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

PROJ_DIM = 64

class BNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = Encoder(); self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    def forward(self, v): return self.bn(self.body(v))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = BNEncoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    pred = nn.Sequential(nn.Linear(PROJ_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    T = time_budget_s * 0.8; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        z = enc(torch.cat([make_view(b, gen), make_view(b, gen)], 0))   # 16-d bottleneck (probed)
        h = proj(z); ha, hb = h[:B], h[B:]                              # 64-d latent (trained)
        loss_pred = F.mse_loss(pred(ha), hb) + F.mse_loss(pred(hb), ha)
        reg = (sigreg(ha, n_dirs=128) + sigreg(hb, n_dirs=128)) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    # settle BatchNorm running statistics on clean inputs (forward passes only, no fitting of a projection)
    enc.train()
    with torch.no_grad():
        for _ in range(20): enc(clean_view(Xt[torch.randint(0, N, (512,), generator=gen)]))
    return make_encode(enc)
