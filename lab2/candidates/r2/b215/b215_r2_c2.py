# IDEA: Handwriting-deformation views: context views get a random small affine warp (rotation, anisotropic scale, shear, sub-pixel shift) and a stroke-intensity gamma before patch masking, and predict the EMA teacher's embedding of the clean image. 1-pixel shifts and masking barely span within-class variation; affine style changes are the nuisance factors that actually separate two writers' "7"s, so invariance to them should tighten classes for the 10-shot probe.
# TAGS: views, target-encoder, masking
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[torch.arange(B), idx]

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map over 2x2 patches; n_drop: (B,) tensor of per-sample drop counts
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(x, keep):
    m = up(keep)
    return torch.cat([x * m, m], 1)

def set_lr(opt, frac, base=2e-3):
    # short warmup then cosine decay, driven by elapsed-time fraction
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def ema_update(tea, stu, m):
    with torch.no_grad():
        for pt, ps in zip(tea.parameters(), stu.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def warp(x, gen, strength):
    # per-sample random affine warp of 8x8 images (bilinear), then random gamma on stroke intensity
    B = x.shape[0]
    r = lambda s: (torch.rand(B, generator=gen) * 2 - 1) * s * strength
    ang = r(0.26); sx = 1 + r(0.15); sy = 1 + r(0.15); sh = r(0.20); tx = r(0.22); ty = r(0.22)
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([sx * c, -sy * s + sh, tx], 1), torch.stack([sx * s, sy * c, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    out = F.grid_sample(x.view(B, 1, 8, 8), grid, mode="bilinear", padding_mode="zeros", align_corners=False).reshape(B, 64)
    gam = torch.exp(r(0.35)).unsqueeze(1)
    return out.clamp(0, 1).pow(gam)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; T = time_budget_s * 0.85
    ones = torch.ones(B, 16)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        clean = view(b, ones)
        with torch.no_grad(): tgt = tea(clean)
        zc = enc(clean)
        loss_pred = 0; reg = sigreg(zc)
        for k in range(2):
            # view 0: warped and lightly masked; view 1: warped and heavily masked
            nd = torch.randint(0, 4, (B,), generator=gen) if k == 0 else torch.randint(4, 10, (B,), generator=gen)
            za = enc(view(warp(b, gen, 1.0), patch_keep(B, nd, gen)))
            loss_pred = loss_pred + F.mse_loss(pred(za), tgt) / 2
            reg = reg + sigreg(za)
        loss = (1 - lam) * loss_pred + lam * reg / 3
        opt.zero_grad(); loss.backward(); opt.step()
        ema_update(tea, enc, 0.99 + 0.009 * min(frac, 1.0))
    return make_encode(enc)
