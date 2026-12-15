# IDEA: Clean-target JEPA with stroke-level deformation views: each context view is a random small affine warp (rotation, scale, shear, sub-pixel shift) of the digit plus patch masking, and must predict the embedding of the clean image. Writer-style deformations are the real within-class nuisance in digits, so invariance to them (not just to 1-px shifts) should tighten classes for a 10-shot probe.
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

def shift_bank(Xt):
    # all 9 one-pixel shifts of every image: (9, N, 64). Pure augmentation, nothing fitted.
    img = F.pad(Xt.view(-1, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(-1, 64) for dy in range(3) for dx in range(3)])

def patch_mask(B, lo, hi, gen):
    # per-sample number of dropped 2x2 patches in [lo, hi]; returns (B,64) pixel mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def masked_view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def affine_warp(x, gen):
    # per-sample small affine warp of (B,64) images, bilinear, zero padding
    B = x.shape[0]
    r = lambda a: (torch.rand(B, generator=gen) * 2 - 1) * a
    ang = r(0.22); sc = 1 + r(0.12); sh = r(0.18)
    cos, sin = torch.cos(ang), torch.sin(ang)
    a11 = sc * cos; a12 = sc * (-sin + sh * cos); a21 = sc * sin; a22 = sc * (cos + sh * sin)
    theta = torch.stack([torch.stack([a11, a12, r(0.3)], 1), torch.stack([a21, a22, r(0.3)], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    return F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(B, 64)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, base_lr, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(clean_view(b))                      # target: clean image, exactly what encode() sees
        loss_pred = 0.0; reg = sigreg(zt)
        for _ in range(2):
            w = affine_warp(b, gen)
            zc = enc(masked_view(w, patch_mask(B, 2, 7, gen)))
            loss_pred = loss_pred + F.mse_loss(pred(zc), zt)
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * loss_pred / 2 + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
