# IDEA: Clean-target EMA JEPA (round-1 best) but context views use small random affine warps (rotation, scale, shear, sub-pixel translation via grid_sample) with lighter patch masking instead of heavy masking alone. Handwriting variation is affine-like, so predicting the clean image's latent from warped views teaches class-relevant invariances that PCA cannot have, while losing less information than dropping many patches.
# TAGS: views, masking, target-encoder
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

def affine_warp(x, gen):
    # per-sample random affine warp of (B,64) images in [0,1], bilinear, zero padded
    B = x.shape[0]
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = r(-0.26, 0.26)                     # about +-15 degrees
    sx = r(0.85, 1.15); sy = sx * r(0.9, 1.1)
    sh = r(-0.2, 0.2)
    tx = r(-0.3, 0.3); ty = r(-0.3, 0.3)     # about +-1.2 px (1 px = 0.25)
    c, s = torch.cos(ang), torch.sin(ang)
    a11 = c / sx; a12 = (-s + sh * c) / sx
    a21 = s / sy; a22 = (c + sh * s) / sy
    theta = torch.stack([torch.stack([a11, a12, tx], 1), torch.stack([a21, a22, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    out = F.grid_sample(x.view(B, 1, 8, 8), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(B, 64)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 256; T = time_budget_s * 0.85; K = 3
    ones = torch.ones(B, 16)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        clean = view(b, ones)
        with torch.no_grad(): tgt = tea(clean)
        ctx = []
        for _ in range(K):
            nd = torch.randint(0, 7, (B,), generator=gen)        # drop 0..6 of 16 patches
            ctx.append(view(affine_warp(b, gen), patch_keep(B, nd, gen)))
        z = enc(torch.cat([clean] + ctx, 0))
        zc, zk = z[:B], z[B:]
        loss_pred = F.mse_loss(pred(zk), tgt.repeat(K, 1))
        reg = (sigreg(zc) + sigreg(zk)) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        ema(tea, enc, 0.99 + 0.009 * min(frac, 1.0))
    return make_encode(enc)
