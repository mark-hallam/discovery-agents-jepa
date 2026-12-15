# IDEA: Question the assumption that "shift + masking" is the right view family. Borrow the classic handwriting-recognition nuisance model (Simard-style small affine warps: rotation, scale, shear, sub-pixel translation, plus stroke-thickness changes via morphological dilation/erosion and contrast jitter): warped+masked contexts predict the latent of the CLEAN image (test-time input), so the encoder becomes invariant to writer-style nuisances that PCA-16 cannot discount.
# TAGS: views, masking, data-use, objective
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

def U(B, lo, hi, gen):
    return lo + (hi - lo) * torch.rand(B, generator=gen)

def warp(x, gen):
    # Per-sample random affine warp (rotation, anisotropic scale, shear, translation), bilinear resampling.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    ang = U(B, -0.26, 0.26, gen)                       # about +-15 degrees
    sx = U(B, 0.85, 1.15, gen); sy = U(B, 0.85, 1.15, gen)
    sh = U(B, -0.2, 0.2, gen)
    tx = U(B, -0.25, 0.25, gen); ty = U(B, -0.25, 0.25, gen)   # +-1 pixel in normalised coords
    c, s = torch.cos(ang), torch.sin(ang)
    a11 = c * sx; a12 = (-s + sh * c) * sy; a21 = s * sx; a22 = (c + sh * s) * sy
    theta = torch.stack([torch.stack([a11, a12, tx], 1), torch.stack([a21, a22, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    out = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    # stroke thickness: blend towards dilation or erosion
    dil = F.max_pool2d(out, 3, 1, 1); ero = -F.max_pool2d(-out, 3, 1, 1)
    a = U(B, -0.4, 0.4, gen).view(B, 1, 1, 1)
    out = torch.where(a > 0, out + a * (dil - out), out + (-a) * (ero - out))
    out = (out * U(B, 0.8, 1.2, gen).view(B, 1, 1, 1)).clamp(0, 1)
    return out.reshape(B, 64)

def make_view(x, gen, max_drop=6):
    B = x.shape[0]
    img = warp(x, gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.82
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zt = enc(clean(b))                                  # target latent: the clean image
        za = enc(make_view(b, gen)); zb = enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt) + 0.5 * F.mse_loss(pred(za), zb)
        loss_reg = sigreg(zt) + 0.25 * (sigreg(za) + sigreg(zb))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
