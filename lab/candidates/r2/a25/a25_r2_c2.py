# IDEA: Handwriting-like deformations as the JEPA's context views: each context is the image under a random per-sample affine warp (rotation +-15 deg, scale 0.85-1.15, shear +-0.15, shift +-1 px, bilinear) plus 0-6 dropped patches, and the predictor must hit the latent of the CLEAN image. PCA cannot be invariant to stroke slant and size, which are the main within-class variations of digits; a latent predictor trained across such warps can, which is where a JEPA can beat PCA-16.
# TAGS: views, masking, data-use
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) long in {0,1,2} (1 = no shift). Zero-padded per-sample shift.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None]; cols = (dx[:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def apply_mask(img, gen, drop):
    # img: (B,64). Drop `drop` (int or (B,) tensor) of 16 2x2 patches per sample. Returns (B,128) view.
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(drop): drop = torch.full((B,), int(drop))
    keep = (rank >= drop[:, None]).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)


def warp_imgs(x, gen):
    # Per-sample random affine warp of 8x8 images, bilinear, zero padding. x: (B,64) -> (B,64)
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = u(-15, 15) * math.pi / 180; sc = u(0.85, 1.15); sh = u(-0.15, 0.15)
    tx = u(-0.25, 0.25); ty = u(-0.25, 0.25)      # +-1 pixel in normalised coords (2/8 per px)
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c, -s + sh, tx], 1), torch.stack([s, c, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    out = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return out.reshape(B, 64).clamp(0, 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0; B = 256
    T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el > T: break
        for g in opt.param_groups:
            g['lr'] = base_lr * min(1.0, (steps + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * el / T)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ctx = []
        for _ in range(2):
            drop = torch.randint(0, 7, (B,), generator=gen)
            ctx.append(apply_mask(warp_imgs(b, gen), gen, drop))
        V = torch.cat(ctx + [clean_view(b)], 0)
        Z = enc(V); z1, z2, zt = Z[:B], Z[B:2 * B], Z[2 * B:]
        P = pred(torch.cat([z1, z2], 0))
        loss_pred = F.mse_loss(P, torch.cat([zt, zt], 0))
        loss = (1 - lam) * loss_pred + lam * (sigreg(z1) + sigreg(z2) + sigreg(zt)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
