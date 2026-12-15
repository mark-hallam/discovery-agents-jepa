# IDEA: Everyone assumes the encoder should be a deep nonlinear map, yet a linear 16-d map (PCA) wins here. Encoder = learned linear map + ReZero-gated MLP (starts linear, adds nonlinearity only as the loss asks), and besides clean-target prediction the predictor must map a view of a MIXED image (lam*xi+(1-lam)*xj) to lam*z_i+(1-lam)*z_j (latent mixup, an equivariance/homomorphism constraint), keeping the code near-linear in the data, which a logistic probe likes.
# TAGS: architecture, objective, views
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
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    S = torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)
    return S[torch.randint(0, 9, (B,), generator=gen), torch.arange(B)]

def view(x, gen, n_drop=4):
    B = x.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([shift(x, gen) * m, m], 1)

def full(x): return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.alpha = nn.Parameter(torch.zeros(1))                 # ReZero gate on the nonlinear branch
    def forward(self, v): return self.lin(v) + self.alpha * self.net(v)

def set_lr(opt, base, frac):
    lr = base * (0.5 * (1 + math.cos(math.pi * min(1.0, frac))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256; mu = 0.5
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 2e-3, el / T)
        idx = torch.randint(0, len(Xt), (B,), generator=gen); b = Xt[idx]
        jdx = torch.randint(0, len(Xt), (B,), generator=gen)
        zt = enc(full(b)); ztj = enc(full(Xt[jdx]))                # clean targets (what the probe reads)
        za = enc(view(b, gen)); zb = enc(view(b, gen))
        l = torch.rand(B, 1, generator=gen) * 0.6 + 0.2
        zm = enc(view(l * b + (1 - l) * Xt[jdx], gen, n_drop=2))   # view of the mixed image
        loss_pred = (F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)) / 2
        loss_mix = F.mse_loss(pred(zm), l * zt + (1 - l) * ztj)
        loss = (1 - lam) * (loss_pred + mu * loss_mix) + lam * (sigreg(zt) + (sigreg(za) + sigreg(zb)) / 2) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
