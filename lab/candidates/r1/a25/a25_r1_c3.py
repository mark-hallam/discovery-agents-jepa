# IDEA: Move the anti-collapse pressure off the probed features: the 16-d embedding (linear skip path + MLP, so near-linear structure like PCA is easy to express) feeds a 64-d expander, and both prediction and SIGReg act in the expander space. The probed 16-d features are then free to keep an anisotropic, variance-ordered geometry instead of being forced to an isotropic Gaussian, which should help a 10-shot linear probe.
# TAGS: architecture, regularizer
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def make_view(x, gen, n_drop=4):
    # Vectorised per-sample augmentation: random shift by up to 1 pixel (per sample, not per batch),
    # then drop n_drop of 16 2x2 patches (per sample).
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    sh = torch.stack([img[:, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = sh[idx, torch.arange(B)]
    keep = torch.ones(B, 16)
    if n_drop > 0:
        drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, drop, 0.)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.lin(v) + self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t_start = time.time()  # count setup (optimizer import can take seconds) against the budget
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    H = 64
    enc = Encoder()
    expander = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, H))
    pred = nn.Sequential(nn.Linear(H, 128), nn.GELU(), nn.Linear(128, H))
    params = list(enc.parameters()) + list(expander.parameters()) + list(pred.parameters())
    base_lr = 1e-3
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = t_start; steps = 0
    T = time_budget_s * 0.85 - 0.3
    while True:
        el = time.time() - t0
        if el > T: break
        frac = el / T
        for g in opt.param_groups: g["lr"] = base_lr * min(1.0, steps / 50.0) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        Z = enc(torch.cat([make_view(b, gen), make_view(b, gen)], 0))
        E = expander(Z); ea, eb = E[:256], E[256:]
        P = pred(E); pa, pb = P[:256], P[256:]
        loss_pred = F.mse_loss(pa, eb) + F.mse_loss(pb, ea)
        loss = (1 - lam) * loss_pred + lam * (sigreg(ea, n_dirs=128) + sigreg(eb, n_dirs=128)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
