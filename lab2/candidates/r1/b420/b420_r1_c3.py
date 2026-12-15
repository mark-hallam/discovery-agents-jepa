# IDEA: Replace the MLP encoder with a small conv net (image + mask as 2 channels) and make views with per-sample random affine warps (rotation, scale, shear, sub-pixel translation) before patch masking. The conv prior plus stroke-preserving geometric views should make the predictable latent content shape rather than pixel position.
# TAGS: architecture, views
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

def patch_mask(B, gen, n_drop_lo=4, n_drop_hi=4):
    # vectorised: drop a per-sample random number of the 16 2x2 patches
    r = torch.rand(B, 16, generator=gen)
    rank = r.argsort(1).argsort(1)
    n_drop = torch.randint(n_drop_lo, n_drop_hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def shift(img, gen):
    # per-sample random shift by up to 1 pixel (vectorised via unfold)
    B = img.shape[0]
    p = F.pad(img, (1, 1, 1, 1))
    win = p.unfold(2, 8, 1).unfold(3, 8, 1)          # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx].unsqueeze(1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def affine(img, gen):
    B = img.shape[0]
    def u(a): return (torch.rand(B, generator=gen) * 2 - 1) * a
    ang = u(0.21); sc = 1 + u(0.12); sh = u(0.15); tx = u(0.22); ty = u(0.22)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([sc * cos, sc * (-sin + sh), tx], 1),
                         torch.stack([sc * sin, sc * cos, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    return F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

def make_view(x, gen):
    B = x.shape[0]
    img = affine(x.view(B, 1, 8, 8), gen)
    mask = patch_mask(B, gen, 3, 6)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 24, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(48, 48, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(48 * 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        return self.head(self.conv(v.view(B, 2, 8, 8)).flatten(1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.78; steps = 0
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (192,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
