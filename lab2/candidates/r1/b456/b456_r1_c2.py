# IDEA: Replace the flat MLP encoder with a small conv encoder (3x3 convs on image+mask channels, pooled to a 16-d head) so translation structure is built in rather than learned from 1,300 images, and train it on richer per-sample affine views (small rotation/scale/shift) before patch masking.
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

def shift_imgs(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    stack = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)  # (B,9,8,8)
    k = torch.randint(0, 9, (B,), generator=gen)
    return stack[torch.arange(B), k]                                                              # (B,8,8)

def patch_mask(B, n_drop, gen):
    # drop n_drop of 16 2x2 patches per sample (vectorised)
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (r >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift_imgs(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def cosine_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def affine_imgs(x, gen):
    # per-sample small rotation (+-12deg), scale (0.9-1.1), shift (up to ~1px)
    B = x.shape[0]
    ang = (torch.rand(B, generator=gen) - 0.5) * 2 * (12 * math.pi / 180)
    sc = 0.9 + 0.2 * torch.rand(B, generator=gen)
    tr = (torch.rand(B, 2, generator=gen) - 0.5) * 2 * 0.25
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tr[:, 0]], 1), torch.stack([sin, cos, tr[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    return F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0]

def make_conv_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = affine_imgs(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.stack([img * mask, mask], 1)          # (B,2,8,8)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.c3 = nn.Conv2d(64, 64, 3, padding=1)
        self.fc = nn.Sequential(nn.Linear(64 * 4, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, v):                               # v: (B,2,8,8)
        h = F.gelu(self.c1(v))
        h = F.avg_pool2d(F.gelu(self.c2(h)), 2)         # 4x4
        h = F.avg_pool2d(F.gelu(self.c3(h)), 2)         # 2x2 (keeps coarse layout)
        return self.fc(h.flatten(1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0
    horizon = time_budget_s * 0.78
    while True:
        el = time.time() - t0
        if el >= horizon: break
        cosine_lr(opt, base_lr, el / horizon)
        b = Xt[torch.randint(0, len(Xt), (128,), generator=gen)]
        za, zb = enc(make_conv_view(b, gen)), enc(make_conv_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)).view(-1, 8, 8)
            return enc(torch.stack([x, torch.ones_like(x)], 1)).numpy()
    return encode
