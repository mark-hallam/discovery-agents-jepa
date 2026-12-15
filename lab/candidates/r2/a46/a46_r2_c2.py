# IDEA: Teach the invariances handwriting actually has: each view gets its own small random affine warp (rotation +-12 deg, scale 0.9-1.1, shear, +-1 px translation, via grid_sample, vectorised) before patch masking, so the latent predictor must map across stroke-geometry changes, not only 1-px shifts. Invariance to small deformations is what classically lets digit features beat PCA; trained to wall-clock with warmup+cosine LR.
# TAGS: views, data-use, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
try:
    import torch._dynamo  # optimizer.step() lazily imports this; pay it at load time, not inside the budget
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

def shift_all(x):
    # (B,64) -> list of 9 shifted (B,64) images (all one-pixel shifts)
    B = x.shape[0]; img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)); out = []
    for dy in range(3):
        for dx in range(3):
            out.append(img[:, :, dy:dy + 8, dx:dx + 8].reshape(B, 64))
    return out

def affine_view(x, gen, n_drop=4, strength=1.0):
    # Per-image random affine warp, then drop n_drop of 16 2x2 patches. Mask channel marks dropped patches.
    B = x.shape[0]
    u = lambda: torch.rand(B, generator=gen) * 2 - 1
    ang = u() * math.radians(12) * strength
    sc = 1 + u() * 0.1 * strength
    sh = u() * 0.15 * strength
    tx = u() * 0.25 * strength; ty = u() * 0.25 * strength      # 0.25 normalised = 1 pixel on 8x8
    c, s = torch.cos(ang), torch.sin(ang)
    th = torch.zeros(B, 2, 3)
    th[:, 0, 0] = c / sc; th[:, 0, 1] = (-s + sh * c) / sc; th[:, 0, 2] = tx
    th[:, 1, 0] = s / sc; th[:, 1, 1] = (c + sh * s) / sc; th[:, 1, 2] = ty
    grid = F.affine_grid(th, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(B, 64)
    img = img.clamp(0, 1)
    keep = torch.ones(B, 16)
    if n_drop > 0:
        drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, drop, 0.0)
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * m, m], 1)

def make_view(x, gen, n_drop=4):
    # Per-image random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    r = torch.arange(8)
    idx = (dy[:, None, None] + r[None, :, None]) * 10 + dx[:, None, None] + r[None, None, :]
    img = torch.gather(img, 1, idx.reshape(B, 64))
    keep = torch.ones(B, 16)
    if n_drop > 0:
        drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, drop, 0.0)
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
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05; steps = 0
    budget = time_budget_s * 0.8; warm = 0.05; dt_step = 0.0
    while True:
        el = time.time() - t0; frac = el / budget
        if frac >= 1.0 or el + 2 * dt_step > budget: break
        ts = time.time()
        lr = base_lr * (frac / warm if frac < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (frac - warm) / (1 - warm))))
        for g in opt.param_groups: g['lr'] = max(lr, 1e-5)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        # context: full-strength warp + 4 dropped patches; target: milder warp + 2 dropped patches (closer to encode() inputs)
        za, zb = enc(affine_view(b, gen, 4, 1.0)), enc(affine_view(b, gen, 2, 0.5))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        if not torch.isfinite(loss): break
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step(); steps += 1
        dt_step = max(0.9 * dt_step, time.time() - ts)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return np.nan_to_num(enc(torch.cat([x, torch.ones_like(x)], 1)).numpy())
    return encode
