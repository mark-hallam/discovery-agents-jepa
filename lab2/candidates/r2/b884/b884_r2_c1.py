# IDEA: Tool from classic handwriting OCR (Simard-style distortions / tangent prop): context views are random small affine distortions of the digit (rotation, scale, shear, sub-pixel translation via bilinear resampling) plus patch masking, and they predict the latent of the CLEAN image; the JEPA then has to factor out exactly the nuisance transforms that separate same-class digits, which 1-pixel integer shifts barely cover.
# TAGS: views, masking, objective, data-use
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

def patch_mask(B, gen, lo, hi):
    # per-sample: drop between lo and hi (inclusive) of the 16 2x2 patches; returns (B,1,8,8) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # short warmup then cosine decay, driven by the fraction of the time budget used
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def affine_view(x, gen, lo=2, hi=8):
    # x: (B,64). Random rotation (+-15 deg), anisotropic scale (0.85..1.15), shear (+-0.2), translation (+-1.25 px),
    # applied with bilinear resampling; then patch masking. Returns (B,128) [image, mask].
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    u = lambda a, b: a + (b - a) * torch.rand(B, generator=gen)
    th = u(-0.26, 0.26); sx = u(0.85, 1.15); sy = u(0.85, 1.15); sh = u(-0.2, 0.2)
    tx = u(-0.31, 0.31); ty = u(-0.31, 0.31)              # 1 px = 0.25 in normalised coords
    c, s = torch.cos(th), torch.sin(th)
    a11 = c * sx; a12 = (-s + sh * c) * sy
    a21 = s * sx; a22 = (c + sh * s) * sy
    theta = torch.stack([torch.stack([a11, a12, tx], 1), torch.stack([a21, a22, ty], 1)], 1)  # (B,2,3)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False).clamp(0, 1)
    mask = patch_mask(B, gen, lo, hi)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time(); T = time_budget_s * 0.8
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zt = enc(clean_view(b))                      # target: clean image (probe-time distribution)
        za = enc(affine_view(b, gen)); zb = enc(affine_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
