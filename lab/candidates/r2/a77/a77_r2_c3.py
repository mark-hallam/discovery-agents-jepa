# IDEA: Clean-target JEPA with the optimisation fixed for a 30 s budget: warmup + cosine-decayed LR (peak 2e-3) and Polyak/EMA weight averaging of the encoder, whose averaged weights are used at encode time. Round 1 put the best JEPA within 0.01 of PCA-16; few-shot probes are sensitive to iterate noise, and averaging late iterates should give flatter, more stable features.
# TAGS: optimisation, target-encoder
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

def make_view(x, gen, drop=4, shift=True):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop `drop` of 16 2x2 patches.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if shift:
        d = torch.randint(0, 3, (2, B), generator=gen)
    else:
        d = torch.ones(2, B, dtype=torch.long)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    img = imgp[torch.arange(B)[:, None, None], rows, cols]
    if drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time(); steps = 0
    import copy
    ema = copy.deepcopy(enc); [p.requires_grad_(False) for p in ema.parameters()]
    T = time_budget_s * 0.8
    while True:
        el = time.time() - t0
        if el > T: break
        frac = el / T
        for g in opt.param_groups: g['lr'] = 2e-3 * min(1.0, (steps + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        drop = int(torch.randint(2, 7, (1,), generator=gen))
        zc = enc(make_view(b, gen, drop=drop, shift=True))      # context: shifted + masked
        zt = enc(make_view(b, gen, drop=0, shift=False))         # target: clean image (test-time input)
        loss_pred = F.mse_loss(pred(zc), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        # Polyak averaging: slow early, then tracks a long tail of late iterates
        d = min(0.998, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, po in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(po, alpha=1 - d)
    enc = ema
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
