# IDEA: Variance reduction for a 10-shot probe: clean-target JEPA (shifted context views with a per-sample 0-6 patch drop predict the clean image's latent) trained with cosine LR, then (a) Polyak/EMA-averaged encoder weights and (b) shift-averaged embeddings at encode time (mean over the clean image and its 8 one-pixel shifts, which the encoder was trained to map consistently). Both smooth the features so each of the 16 dims carries less sample noise, which is what a 100-label probe punishes.
# TAGS: optimisation, other, views
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift_fixed(x, dx, dy):
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return imgp[:, dy:dy + 8, dx:dx + 8].reshape(B, 64)

def make_view(x, gen, max_drop=6):
    # Vectorised per-sample shift (up to 1 px) and per-sample drop of 0..max_drop of 16 2x2 patches.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (2, B), generator=gen)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    img = imgp[torch.arange(B)[:, None, None], rows, cols]
    drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= drop).float()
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

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    ema = copy.deepcopy(enc); ema_p = list(ema.parameters()); enc_p = list(enc.parameters())
    base_lr = 1e-3
    opt = torch.optim.AdamW(enc_p + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0; B = 256
    T = time_budget_s * 0.80
    while True:
        el = time.time() - t0
        if el > T: break
        frac = el / T
        for g in opt.param_groups:
            g["lr"] = base_lr * min(1.0, (steps + 1) / 50.0) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        V = torch.cat([clean_view(b), make_view(b, gen), make_view(b, gen)], 0)
        Z = enc(V); zt, z1, z2 = Z[:B], Z[B:2 * B], Z[2 * B:]
        P = pred(torch.cat([z1, z2], 0))
        loss_pred = F.mse_loss(P, torch.cat([zt, zt], 0))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + sigreg(z1) + sigreg(z2)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        # Polyak averaging: short memory early, ~0.998 later (warm start so the average tracks the end of training)
        decay = min(0.998, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, pn in zip(ema_p, enc_p): pe.mul_(decay).add_(pn, alpha=1 - decay)
    ema.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            z = 2 * ema(clean_view(x))
            for dx in range(3):
                for dy in range(3):
                    if dx == 1 and dy == 1: continue
                    z = z + ema(clean_view(shift_fixed(x, dx, dy)))
            return (z / 10).numpy()
    return encode
