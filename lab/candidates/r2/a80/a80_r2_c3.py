# IDEA: Standard MNIST-style augmentation in the views: each view gets its own small random affine warp (rotation +-12 deg, scale 0.9-1.1, shear +-0.1, translation +-1 px) before patch masking, so the predicted latent must be invariant to the nuisance deformations that PCA's pixel axes cannot ignore. Wall-clock cosine training with EMA weights; encode on the clean image.
# TAGS: views, data-use, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
try:
    import torch._dynamo  # optimizer.step() lazily imports this (~2-3 s); load it outside the budget
except Exception:
    pass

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

_R = torch.arange(8)

def shift(x, dx, dy):
    # x: (B,64); dx, dy: (B,) ints in {0,1,2}; per-image shift by up to 1 pixel with zero fill
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    idx = (dy[:, None, None] + _R[None, :, None]) * 10 + dx[:, None, None] + _R[None, None, :]
    return torch.gather(img, 1, idx.reshape(B, 64))

def affine(x, gen):
    # Per-image random affine warp of the 8x8 image (bilinear, zero fill).
    B = x.shape[0]
    u = lambda: torch.rand(B, generator=gen) * 2 - 1
    ang = u() * math.radians(12); sc = 1 + 0.1 * u(); sh = 0.1 * u()
    tx = u() * 0.25; ty = u() * 0.25          # 1 px = 2/8 in normalised coords
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c, -s + sh, tx], 1), torch.stack([s, c, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    return F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(B, 64)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = affine(x, gen)
    drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
    keep = torch.ones(B, 16).scatter_(1, drop, 0.0)
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * m, m], 1)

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
    params = list(enc.parameters()) + list(pred.parameters())
    base_lr = 1e-3
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05; steps = 0
    budget = time_budget_s * 0.85; warm = 0.05; dt_step = 0.0
    while True:
        el = time.time() - t0; frac = el / budget
        if frac >= 1.0 or el + 2 * dt_step > budget: break
        ts = time.time()
        lr = base_lr * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * (frac - warm) / (1 - warm))))
        for g in opt.param_groups: g['lr'] = max(lr, 2e-5)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step(); steps += 1
        d = min(0.995, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(pm, alpha=1 - d)
        dt_step = max(0.9 * dt_step, time.time() - ts)
    enc = ema; enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32)); B = x.shape[0]
            ones = torch.ones_like(x)
            return np.nan_to_num(enc(torch.cat([x, ones], 1)).numpy())
    return encode
