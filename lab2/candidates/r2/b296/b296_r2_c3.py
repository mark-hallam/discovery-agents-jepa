# IDEA: Everyone assumes the encoder is an MLP on a flat 128-vector, so it must relearn every stroke detector at every position from 1,300 images and the shift views fight its lack of structure. Here the encoder is a small weight-shared conv net over the 8x8 grid (image and mask as two channels) with spatial pooling to a 16-d code, trained with masked/shifted contexts predicting the clean image's latent. Translation-shared features should give tighter class clusters per unlabeled image.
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

_AR = torch.arange(8)

def shift_imgs(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels; returns (B,8,8) and shifts (B,2) in {-1,0,1}
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (max_shift,) * 4)
    d = torch.randint(0, 2 * max_shift + 1, (B, 2), generator=gen)
    rows = d[:, 0:1] + _AR; cols = d[:, 1:2] + _AR
    out = img[torch.arange(B)[:, None, None], rows[:, :, None], cols[:, None, :]]
    return out, (d - max_shift).float()

def patch_keep(B, lo, hi, gen):
    # (B,16) 0/1 keep mask over 2x2 patches; each sample drops a random number in [lo, hi] of patches
    ndrop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= ndrop).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def view_from(img, keep):
    m = up(keep)
    return torch.cat([img.reshape(-1, 64) * m, m], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 24, 3, padding=1)
        self.c2 = nn.Conv2d(24, 48, 3, padding=1)
        self.c3 = nn.Conv2d(48, 48, 3, padding=1)
        self.fc = nn.Sequential(nn.Linear(48 * 16, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        h = v.view(B, 2, 8, 8)
        h = F.gelu(self.c1(h))
        h = F.avg_pool2d(F.gelu(self.c2(h)), 2)          # 4x4
        h = h + F.gelu(self.c3(h))                       # residual block at 4x4
        return self.fc(h.reshape(B, -1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); B = 192
    limit = time_budget_s * 0.76
    while True:
        frac = (time.time() - t0) / limit
        if frac >= 1.0: break
        set_lr(opt, frac, base=2e-3)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        i1, _ = shift_imgs(b, gen); i2, _ = shift_imgs(b, gen)
        c1 = view_from(i1, patch_keep(B, 3, 8, gen)); c2 = view_from(i2, patch_keep(B, 3, 8, gen))
        z = enc(torch.cat([c1, c2, full_view(b)], 0))
        z1, z2, zt = z[:B], z[B:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(z1), zt) + F.mse_loss(pred(z2), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(z1) + sigreg(z2) + 2 * sigreg(zt)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode
