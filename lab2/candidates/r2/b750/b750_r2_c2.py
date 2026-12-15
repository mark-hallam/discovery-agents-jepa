# IDEA: Handwriting-physics views. Real within-class variation in digits is pen kinematics (slant/shear, small rotation, aspect, stroke thickness), not 1-pixel shifts, and PCA keeps exactly that variance. Context views are randomly slanted/rotated/rescaled, thickened or thinned (dilate/erode) and masked; they must predict the CLEAN undeformed image's latent, so only deformation-invariant (shape) features are predictable and survive, cutting within-class spread for the 10-shot probe.
# TAGS: views, masking, objective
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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B,64). Per-sample shift by up to 1 pixel, then drop n_drop (int or (lo,hi)) of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if shift:
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    else:
        dy = torch.ones(B, dtype=torch.long); dx = torch.ones(B, dtype=torch.long)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = img[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen) if isinstance(n_drop, tuple) else n_drop
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # short warm-up then cosine decay on the wall-clock fraction
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def pen_deform(x, gen):
    # x: (B,64). Random affine (rotation, slant shear, anisotropic scale, sub-pixel shift) + stroke width change.
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    th, sh = u(-0.22, 0.22), u(-0.35, 0.35)
    sx, sy = u(0.88, 1.12), u(0.88, 1.12)
    tx, ty = u(-0.22, 0.22), u(-0.22, 0.22)            # 0.25 = one pixel in normalised coords
    c, s = torch.cos(th), torch.sin(th)
    M = torch.zeros(B, 2, 3)
    M[:, 0, 0] = sx * c; M[:, 0, 1] = sx * (-s + sh * c); M[:, 0, 2] = tx
    M[:, 1, 0] = sy * s; M[:, 1, 1] = sy * (c + sh * s);  M[:, 1, 2] = ty
    img = x.view(B, 1, 8, 8)
    grid = F.affine_grid(M, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    dil = F.max_pool2d(img, 3, 1, 1); ero = -F.max_pool2d(-img, 3, 1, 1)
    w = u(-0.45, 0.45).view(B, 1, 1, 1)
    img = torch.where(w > 0, img + w * (dil - img), img + (-w) * (ero - img))
    return img.reshape(B, 64).clamp(0, 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        v1 = make_view(pen_deform(b, gen), gen, n_drop=(2, 7), shift=False)
        v2 = make_view(pen_deform(b, gen), gen, n_drop=(2, 7), shift=False)
        z = enc(torch.cat([v1, v2, clean_view(b)])); z1, z2, zt = z[:B], z[B:2 * B], z[2 * B:]
        # two deformed contexts predict the clean target, plus the symmetric context<->context term
        loss_pred = F.mse_loss(pred(z1), zt) + F.mse_loss(pred(z2), zt) + 0.5 * (F.mse_loss(pred(z1), z2) + F.mse_loss(pred(z2), z1))
        loss = (1 - lam) * loss_pred / 1.5 + lam * (0.6 * sigreg(zt) + 0.2 * sigreg(z1, n_dirs=16) + 0.2 * sigreg(z2, n_dirs=16))
        opt.zero_grad(); loss.backward(); opt.step()
    return finish(enc)
