# IDEA: Drop the assumption that masking plus 1-pixel shifts are the right corruptions. Context views get the nuisances that actually vary within a digit class (small rotation, scale, shear, sub-pixel translation via bilinear warps; stroke thickening/thinning; contrast) plus lighter patch masking, and must predict the CLEAN image's latent, so the 16 dims are pushed to ignore handwriting style and keep identity.
# TAGS: views, masking, data-use, target-encoder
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
    patches = F.unfold(img, 8)                                  # (B, 64, 9)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), :, idx]

def rand_mask(B, lo, hi, gen):
    # (B,64) 0/1 pixel mask dropping between lo and hi of the 16 2x2 patches per row
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def warp(x, gen):
    # per-sample random affine warp (rotation, anisotropic scale, shear, translation), bilinear
    B = x.shape[0]
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    th = r(-0.22, 0.22); sx = r(0.88, 1.12); sy = r(0.88, 1.12); sh = r(-0.18, 0.18)
    tx = r(-0.25, 0.25); ty = r(-0.25, 0.25)                    # up to 1 pixel
    c, s = torch.cos(th), torch.sin(th)
    A = torch.stack([torch.stack([c / sx, (-s + sh) / sx, tx], 1),
                     torch.stack([s / sy, c / sy, ty], 1)], 1)   # (B,2,3)
    grid = F.affine_grid(A, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    # stroke thickness jitter: blend towards 3x3 dilation or erosion for a third of the samples each
    dil = F.max_pool2d(img, 3, 1, 1); ero = -F.max_pool2d(-img, 3, 1, 1)
    u = torch.rand(B, 1, 1, 1, generator=gen); a = 0.5 * torch.rand(B, 1, 1, 1, generator=gen)
    img = torch.where(u < 1 / 3, (1 - a) * img + a * dil, torch.where(u < 2 / 3, (1 - a) * img + a * ero, img))
    img = img * r(0.8, 1.15).view(B, 1, 1, 1)                   # contrast
    return img.clamp(0, 1).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(pack(x, torch.ones_like(x))).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; T = time_budget_s * 0.85
    B = 256; ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(pack(b, ones))                                          # clean target
        za = enc(pack(warp(b, gen), rand_mask(B, 2, 6, gen)))            # style-perturbed, masked contexts
        zb = enc(pack(warp(b, gen), rand_mask(B, 2, 6, gen)))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        reg = sigreg(zt) + 0.25 * (sigreg(za) + sigreg(zb))
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
