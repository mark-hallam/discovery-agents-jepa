# IDEA: Best round-1 objective (shifted+masked context predicts the latent of the CLEAN image) made stabler and lower-variance at probe time: two contexts per image with 0-6 patches dropped (so shifted clean images are in-distribution), cosine LR over the full budget, Polyak/EMA weight averaging of the encoder, and encode() averaging the embedding over the 9 one-pixel shifts of each clean image.
# TAGS: optimisation, views, other
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def make_view(x, gen, lo=2, hi=6, shift=True):
    # Vectorised per-sample view: random shift by up to 1 pixel, then drop a per-sample number
    # (lo..hi) of the 16 2x2 patches.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (2, B), generator=gen) if shift else torch.ones(2, B, dtype=torch.long)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    img = imgp[torch.arange(B)[:, None, None], rows, cols]
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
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

def cos_lr(opt, base, el, T, steps, warm=50):
    f = min(1.0, (steps + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, el / T))))
    for g in opt.param_groups: g['lr'] = base * f

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0; B = 256
    T = time_budget_s * 0.8
    while True:
        el = time.time() - t0
        if el > T: break
        cos_lr(opt, 1e-3, el, T, steps)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ctx = torch.cat([make_view(b, gen, 0, 6), make_view(b, gen, 2, 6)], 0)
        Z = enc(torch.cat([ctx, clean_view(b)], 0))
        zc, zt = Z[:2 * B], Z[2 * B:]
        loss_pred = F.mse_loss(pred(zc), zt.repeat(2, 1))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        d = min(0.998, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, po in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(po, alpha=1 - d)
    ema.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32)); M = x.shape[0]
            imgp = F.pad(x.view(M, 8, 8), (1, 1, 1, 1))
            outs = []
            for dy in range(3):
                for dx in range(3):
                    xs = imgp[:, dy:dy + 8, dx:dx + 8].reshape(M, 64)
                    w = 2.0 if (dy == 1 and dx == 1) else 1.0
                    outs.append(w * ema(clean_view(xs)))
            return (torch.stack(outs, 0).sum(0) / 10.0).numpy()
    return encode
