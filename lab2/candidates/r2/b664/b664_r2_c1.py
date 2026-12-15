# IDEA: Name the assumption "the JEPA encoder should be a deep nonlinear map" (yet linear PCA-16 wins): the encoder is a learned linear highway W*v plus a down-weighted residual MLP (gate starts at 0.1), and the predictor is linear plus a small residual, so masked->clean latent prediction mostly learns predictable linear directions (PCA-like geometry a 10-shot linear probe likes) with nonlinear corrections only where they pay.
# TAGS: architecture, predictor, views, objective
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
    # Vectorised. Per-sample shift by up to 1 pixel, then drop n_drop (int or (B,1) tensor) of 16 2x2 patches.
    B = x.shape[0]
    pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = pad[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

class Encoder(nn.Module):
    # z = W v + g * MLP(v): a linear "highway" carries the bulk of the code; the MLP adds learned nonlinear corrections.
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.mlp = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.gate = nn.Parameter(torch.tensor(0.1))
    def forward(self, v): return self.lin(v) + self.gate * self.mlp(v)

class Predictor(nn.Module):
    # near-linear predictor (Kalman-style linear map) with a small residual MLP
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(EMB_DIM, EMB_DIM)
        self.res = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
        nn.init.zeros_(self.res[2].weight); nn.init.zeros_(self.res[2].bias)
    def forward(self, z): return self.lin(z) + 0.3 * self.res(z)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        nd1 = torch.randint(3, 10, (B, 1), generator=gen); nd2 = torch.randint(3, 10, (B, 1), generator=gen)
        v = torch.cat([clean_view(b), make_view(b, gen, nd1), make_view(b, gen, nd2)], 0)
        z = enc(v); zc, z1, z2 = z[:B], z[B:2 * B], z[2 * B:]
        # masked+shifted context -> clean (probe-time) target latent
        loss_pred = F.mse_loss(pred(z1), zc) + F.mse_loss(pred(z2), zc)
        loss_reg = 0.5 * sigreg(zc) + 0.25 * (sigreg(z1) + sigreg(z2))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
