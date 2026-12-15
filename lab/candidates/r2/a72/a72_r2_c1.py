# IDEA: Keep the best round-1 objective (shifted+masked context predicts the latent of the CLEAN test-time image) but fix the optimisation: two contexts per clean target per step, warmup+cosine LR decay over the time budget, and a Polyak/EMA copy of the encoder used at encode time, so the final embedding is a smooth, low-noise average rather than a noisy last iterate.
# TAGS: optimisation, views, masking
import time, copy, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def patch_mask(B, drop, gen):
    # per-sample: drop `drop` of 16 2x2 patches (drop may be a (B,) tensor). Returns (B, 8, 8).
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(drop): drop = torch.full((B,), int(drop))
    keep = (rank >= drop[:, None]).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)

def shift_imgs(x, gen):
    # per-sample random integer shift by up to 1 pixel, zero fill. Returns (B, 8, 8).
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (2, B), generator=gen)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols]

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_context(b, gen):
    B = b.shape[0]
    img = shift_imgs(b, gen)
    drop = torch.randint(1, 8, (B,), generator=gen)
    m = patch_mask(B, drop, gen)
    return torch.cat([(img * m).reshape(B, 64), m.reshape(B, 64)], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    ema = copy.deepcopy(enc)
    for p in ema.parameters(): p.requires_grad_(False)
    params = list(enc.parameters()) + list(pred.parameters())
    base_lr = 1.5e-3
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05
    budget = time_budget_s * 0.85; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        warm = min(1.0, (steps + 1) / 100)
        lr = base_lr * warm * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zt = enc(clean_view(b))
        zc1 = enc(make_context(b, gen)); zc2 = enc(make_context(b, gen))
        loss_pred = (F.mse_loss(pred(zc1), zt) + F.mse_loss(pred(zc2), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + (sigreg(zc1) + sigreg(zc2)) / 2) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        # Polyak/EMA average of the encoder, started after warmup; decay ramps toward 0.998
        k = steps - 100
        d = 0.0 if k < 1 else min(0.998, 1 - 1 / (1 + 0.05 * k))
        with torch.no_grad():
            for pe, po in zip(ema.parameters(), enc.parameters()):
                pe.mul_(d).add_(po, alpha=1 - d)
    ema.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return ema(clean_view(x)).numpy()
    return encode
