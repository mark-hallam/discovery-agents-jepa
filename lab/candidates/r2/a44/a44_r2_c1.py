# IDEA: Clean-target JEPA (the best round-1 recipe) with digit-specific nuisance augmentation on the context side: per-sample random affine warps (rotation, scale, shear, sub-pixel shift), stroke-thickness changes (soft dilation/erosion) and 0-4 dropped patches. The predictor must recover the clean image's latent from a warped view, so pose and stroke detail that PCA spends dimensions on are pushed out of the 16-d code and class shape fills it.
# TAGS: views, data-use, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def warp_view(x, gen, max_drop=4):
    # Vectorised per-sample affine warp + stroke thickness change + patch drop.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    u = lambda: torch.rand(B, generator=gen) * 2 - 1
    ang = u() * math.radians(15); sc = 1 + 0.12 * u(); sh = 0.2 * u()
    tx = u() * 0.25; ty = u() * 0.25            # up to 1 pixel (2/8 in normalised coords)
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = c / sc; theta[:, 0, 1] = (-s + sh * c) / sc; theta[:, 0, 2] = tx
    theta[:, 1, 0] = s / sc; theta[:, 1, 1] = (c + sh * s) / sc; theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    r = torch.rand(B, 1, 1, 1, generator=gen)
    dil = F.max_pool2d(img, 3, 1, 1); ero = -F.max_pool2d(-img, 3, 1, 1)
    img = torch.where(r < 0.25, 0.6 * img + 0.4 * dil, torch.where(r < 0.5, 0.6 * img + 0.4 * ero, img))
    drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = (img * mask).clamp(0, 1)
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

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
        frac = el / T
        for g in opt.param_groups:
            g["lr"] = base_lr * min(1.0, (steps + 1) / 50.0) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        V = torch.cat([clean_view(b), warp_view(b, gen), warp_view(b, gen)], 0)
        Z = enc(V); zt, z1, z2 = Z[:B], Z[B:2 * B], Z[2 * B:]
        P = pred(torch.cat([z1, z2], 0))
        loss_pred = F.mse_loss(P, torch.cat([zt, zt], 0))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + sigreg(z1) + sigreg(z2)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
