# IDEA: Shift-marginalised clean target: masked+shifted context views predict the EMA teacher's embedding averaged over all 9 one-pixel shifts of the clean image, and encode() likewise averages the learned encoder over the 9 shifts. The target is lower-variance and exactly shift-invariant, and the probed feature is a smooth, learned shift-pooled code, the kind of invariance a linear PCA projection lacks.
# TAGS: target-encoder, objective, views, other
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

def all_shifts(x):
    # (B,64) -> (B,9,64): every shift by up to 1 pixel (zero padded)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)

def patch_keep(B, n_drop, gen):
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
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def ema(tea, enc, m):
    with torch.no_grad():
        for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

def pooled(enc, x):
    # mean embedding over the 9 shifts of clean images x (B,64)
    B = x.shape[0]
    s = all_shifts(x).reshape(B * 9, 64)
    return enc(torch.cat([s, torch.ones_like(s)], 1)).view(B, 9, EMB_DIM).mean(1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return torch.cat([pooled(enc, x[i:i + 512]) for i in range(0, len(x), 512)], 0).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 192; T = time_budget_s * 0.85; K = 3
    ar = torch.arange(B)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        with torch.no_grad(): tgt = pooled(tea, b)
        sh = all_shifts(b)
        clean = view(b, torch.ones(B, 16))
        ctx = []
        for _ in range(K):
            xs = sh[ar, torch.randint(0, 9, (B,), generator=gen)]
            nd = torch.randint(3, 10, (B,), generator=gen)       # drop 3..9 of 16 patches
            ctx.append(view(xs, patch_keep(B, nd, gen)))
        z = enc(torch.cat([clean] + ctx, 0))
        zc, zk = z[:B], z[B:]
        loss_pred = (F.mse_loss(pred(zk), tgt.repeat(K, 1)) * K + F.mse_loss(pred(zc), tgt)) / (K + 1)
        reg = (sigreg(zc) + sigreg(zk)) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        ema(tea, enc, 0.99 + 0.009 * min(frac, 1.0))
    return make_encode(enc)
