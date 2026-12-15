# IDEA: Masked-to-clean JEPA (best r1 candidate) with geometric augmentation of the context views: each heavily masked context is also randomly rotated (+-15 deg), scaled, sheared and sub-pixel shifted before predicting the clean target's embedding. Handwriting varies mostly by such small deformations, so forcing the latent to be predictable across them should group same-class digits better than shift+mask alone, which PCA cannot do.
# TAGS: views, masking, predictor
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

def shift(x, gen, max_s=1):
    # per-sample random shift by up to max_s pixels (vectorised)
    B = x.shape[0]; P = max_s
    img = F.pad(x.view(B, 8, 8), (P, P, P, P))
    dy = torch.randint(0, 2 * P + 1, (B,), generator=gen); dx = torch.randint(0, 2 * P + 1, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols]          # (B, 8, 8)

def patch_mask(B, n_drop, gen):
    # drop n_drop (int or (B,) tensor) of 16 2x2 patches per sample; returns (B, 64) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (rank >= nd[:, None]).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def make_view(x, gen, n_drop=4, max_s=1):
    B = x.shape[0]
    img = shift(x, gen, max_s).reshape(B, 64)
    mask = patch_mask(B, n_drop, gen) if (torch.is_tensor(n_drop) or n_drop > 0) else torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def affine_view(x, gen, n_drop):
    # random small affine warp (rotation, anisotropic scale, shear, sub-pixel and pixel translation) then patch masking
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    th = u(-0.26, 0.26); sx = u(0.88, 1.12); sy = u(0.88, 1.12); sh = u(-0.2, 0.2)
    tx = u(-0.25, 0.25); ty = u(-0.25, 0.25)          # +-1 pixel in normalised coords
    c, s = torch.cos(th), torch.sin(th)
    A = torch.stack([torch.stack([c * sx, -s * sy + sh, tx], 1), torch.stack([s * sx, c * sy, ty], 1)], 1)
    grid = F.affine_grid(A, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(B, 64)
    mask = patch_mask(B, n_drop, gen)
    return torch.cat([img * mask, mask], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 256; lim = time_budget_s * 0.8
    dt = 0.0
    while True:
        el = time.time() - t0
        if el + 2 * dt >= lim: break
        ts = time.time()
        set_lr(opt, 2e-3, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        nd = torch.randint(3, 10, (2 * B,), generator=gen)            # 3..9 of 16 patches dropped
        ctx = affine_view(torch.cat([b, b]), gen, nd)                  # warped + masked contexts
        tgt = make_view(b, gen, n_drop=0)                              # clean target, integer shift only
        z = enc(torch.cat([ctx, tgt])); zc, zt = z[:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(zc), torch.cat([zt, zt]))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(zc[:B]) + 0.5 * sigreg(zc[B:])) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        dt = 0.8 * dt + 0.2 * (time.time() - ts) if dt > 0 else time.time() - ts
    return make_encode(enc)
