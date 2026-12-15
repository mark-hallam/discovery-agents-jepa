# IDEA: The views decide which nuisances the embedding forgets, and the baseline only offers 1-pixel shifts and patch dropout, never the writing-style variation (slant, rotation, size, stroke width) that actually separates same-class digits. Each view gets its own random small affine warp (rotation, shear, anisotropic scale, subpixel shift) plus stroke thickening/thinning, so prediction across views makes the latent invariant to handwriting style; second-moment regulariser (best archive result) replaces SIGReg and a clean view keeps encode() inputs in-distribution.
# TAGS: views, data-use, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1) (kept for reference; unused)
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

def style_warp(x, gen):
    # Per-sample random handwriting-style transform of (B,64) images in [0,1].
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = u(-0.22, 0.22)                     # about +-12.5 degrees
    sh = u(-0.2, 0.2)                        # shear (slant)
    sx = u(0.88, 1.12); sy = u(0.88, 1.12)   # anisotropic scale
    tx = u(-0.25, 0.25); ty = u(-0.25, 0.25) # up to 1 pixel (2/8 per pixel in normalised coords)
    c, s = torch.cos(ang), torch.sin(ang)
    a11 = c * sx; a12 = (-s + sh * c) * sy
    a21 = s * sx; a22 = (c + sh * s) * sy
    theta = torch.stack([torch.stack([a11, a12, tx], 1), torch.stack([a21, a22, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    # stroke width: blend towards a 3x3 dilation (t>0) or erosion (t<0)
    t = u(-0.35, 0.35).view(B, 1, 1, 1)
    dil = F.max_pool2d(img, 3, 1, 1); ero = -F.max_pool2d(-img, 3, 1, 1)
    img = torch.where(t > 0, img + t * (dil - img), img + (-t) * (ero - img))
    return img.clamp(0, 1).reshape(B, 64)

def patch_keep(B, gen, lo, hi):
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (r >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen):
    img = style_warp(x, gen); m = patch_keep(x.shape[0], gen, 0, 4)
    return torch.cat([img * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def moment_reg(z):
    # second moments only: unit per-dim std, decorrelated dims; higher moments left free for class clusters
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).pow(2).mean() + (std - 1).pow(2).mean() * 0.1 + off.pow(2).sum() / z.shape[1]

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))) + 1e-5
    for g in opt.param_groups: g["lr"] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.82; B = 256
    ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        za = enc(make_view(b, gen)); zb = enc(make_view(b, gen))
        zf = enc(torch.cat([b, ones], 1))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za) + 0.5 * (F.mse_loss(pa, zf) + F.mse_loss(pb, zf))
        reg = (moment_reg(za) + moment_reg(zb) + moment_reg(zf)) / 3
        loss = loss_pred + 2.0 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
