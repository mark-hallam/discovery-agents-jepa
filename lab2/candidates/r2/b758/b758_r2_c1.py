# IDEA: Combine the two best round-1 directions: a small conv encoder (weight sharing suits shifted 8x8 digits; image+mask as 2 channels) ending in a non-affine BatchNorm 16-d code, trained with the asymmetric objective where heavily masked (4-10 of 16 patches) context views predict the clean, unmasked target embedding. The conv prior should add class-relevant stroke features while the clean target keeps training on the test-time input distribution.
# TAGS: architecture, masking, views
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift(x, gen, idx=None):
    # per-sample random shift by up to 1 pixel (vectorised); returns (B,8,8) and the shift index 0..8
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    if idx is None: idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)], idx

def patch_keep(B, n_drop, gen):
    # (B,16) keep indicators: drops n_drop (int or (B,) tensor) of the 16 2x2 patches per sample
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def keep_to_mask(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img, sidx = shift(x, gen); keep = patch_keep(B, n_drop, gen); mask = keep_to_mask(keep)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1), keep, sidx

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def clean_input(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU())   # 64 x 4 x 4
        self.fc = nn.Sequential(nn.Linear(64 * 16, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    def forward(self, v):
        B = v.shape[0]
        return self.bn(self.fc(self.conv(v.view(B, 2, 8, 8)).reshape(B, -1)))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1.5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 128
    dt = 0.0                                            # duration of the slowest recent step, to stop safely in budget
    while True:
        ts = time.time(); frac = (ts - t0) / T
        if frac >= 1 or ts - t0 + 2 * dt > T: break
        set_lr(opt, 1.5e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        vt = make_view(b, gen, 0)[0]
        vc1 = make_view(b, gen, torch.randint(4, 11, (B,), generator=gen))[0]
        vc2 = make_view(b, gen, torch.randint(4, 11, (B,), generator=gen))[0]
        z = enc(torch.cat([vt, vc1, vc2], 0))          # one BN batch over all views
        zt, zc1, zc2 = z[:B], z[B:2 * B], z[2 * B:]
        loss_pred = (F.mse_loss(pred(zc1), zt) + F.mse_loss(pred(zc2), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (2 * sigreg(zt) + sigreg(zc1) + sigreg(zc2)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
        dt = max(0.9 * dt, time.time() - ts)
    # refresh BN running statistics on clean inputs so eval-mode outputs are standardised
    with torch.no_grad():
        enc.bn.reset_running_stats(); enc.bn.momentum = None; enc.train()
        for i in range(0, len(Xt), 256): enc(clean_input(Xt[i:i + 256]))
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_input(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
