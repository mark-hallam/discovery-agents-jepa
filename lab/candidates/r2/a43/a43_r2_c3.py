# IDEA: Harder, more varied view drills: each view gets a per-sample random small affine warp (rotation up to +-12 deg, scale 0.9-1.1, sub-pixel translation up to 1 px), contrast jitter, then patch masking, with the warp strength ramped up over training. PCA is not invariant to writing slant, size or position; predicting latents across these warps should make the 16-d code keep digit identity and drop nuisance.
# TAGS: views, masking, optimisation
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

_R = torch.arange(8)

def shift_imgs(x, dx, dy):
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    idx = (dy[:, None, None] + _R[None, :, None]) * 10 + dx[:, None, None] + _R[None, None, :]
    return torch.gather(img, 1, idx.reshape(B, 64))

def make_view(x, gen, n_drop=4, strength=1.0):
    # Per-sample random affine warp (rotation, scale, translation) + contrast jitter, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    u = torch.rand(B, 4, generator=gen) * 2 - 1
    ang = u[:, 0] * (12 * np.pi / 180) * strength
    sc = 1 + 0.1 * u[:, 1] * strength
    tx, ty = 0.25 * u[:, 2], 0.25 * u[:, 3]          # 0.25 in normalised coords = 1 pixel
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, align_corners=False, padding_mode='zeros').reshape(B, 64)
    img = (img * (1 + 0.2 * strength * (torch.rand(B, 1, generator=gen) * 2 - 1))).clamp(0, 1)
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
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
    torch.manual_seed(seed); torch.set_num_threads(1); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    Xt = torch.from_numpy(X); lam = 0.05; steps = 0; budget = time_budget_s * 0.82
    base_lr = 1e-3; dt_step = 0.0
    while True:
        el = time.time() - t0
        if el + 2 * dt_step > budget: break
        frac = el / budget; ts = time.time()
        lr = base_lr * min(1.0, (steps + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        s = 0.4 + 0.6 * min(1.0, frac / 0.5)          # warp strength ramps up over the first half
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen, 4, s)), enc(make_view(b, gen, 4, s))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        dt_step = max(0.9 * dt_step, time.time() - ts)
        d = min(0.995, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(pm, alpha=1 - d)
    enc = ema; enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); B = x.shape[0]
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
