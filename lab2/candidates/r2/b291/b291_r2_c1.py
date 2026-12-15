# IDEA: Wide latent target through the 16-d bottleneck: besides predicting the clean view's 16-d embedding, the 16-d embedding of masked contexts (and of the clean view) must predict an EMA target encoder's batch-standardised 256-d hidden features of the clean image. Like PCA keeps max pixel variance, this forces the bottleneck to keep max information about a rich latent, instead of only what SIGReg plus invariance leave.
# TAGS: objective, target-encoder, predictor, masking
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]                      # (B,8,8)

def patch_mask(B, n_drop, gen):
    # n_drop: int or (B,) tensor; drops that many of the 16 2x2 patches per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    keep = (rank >= n_drop.view(B, 1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.head = nn.Linear(256, EMB_DIM)
    def forward(self, v): return self.head(self.trunk(v))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    predh = nn.Sequential(nn.Linear(EMB_DIM, 256), nn.GELU(), nn.Linear(256, 256))
    params = list(enc.parameters()) + list(pred.parameters()) + list(predh.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; alpha = 1.0; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    dt = 0.0
    while True:
        ts = time.time(); frac = (ts - t0) / T
        if frac >= 1 or (ts - t0) + 2 * dt > T: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        with torch.no_grad():
            ht = tgt.trunk(torch.cat([b, torch.ones_like(b)], 1))      # wide latent of the clean, unshifted image
            ht = (ht - ht.mean(0)) / (ht.std(0) + 1e-4)
        zt = enc(make_view(b, gen, 0))
        zc1 = enc(make_view(b, gen, torch.randint(4, 11, (B,), generator=gen)))
        zc2 = enc(make_view(b, gen, torch.randint(4, 11, (B,), generator=gen)))
        loss_pred = (F.mse_loss(pred(zc1), zt) + F.mse_loss(pred(zc2), zt)) / 2
        loss_wide = (F.mse_loss(predh(zc1), ht) + F.mse_loss(predh(zc2), ht) + F.mse_loss(predh(zt), ht)) / 3
        loss = (1 - lam) * (loss_pred + alpha * loss_wide) + lam * (2 * sigreg(zt) + sigreg(zc1) + sigreg(zc2)) / 4
        opt.zero_grad(); loss.backward(); opt.step(); dt = 0.9 * dt + 0.1 * (time.time() - ts) if dt else time.time() - ts
        m = 0.99 + 0.009 * min(1.0, frac)
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
