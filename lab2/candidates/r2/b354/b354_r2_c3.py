# IDEA: Build shift invariance into the encoder itself with the Reynolds operator (group averaging from invariant theory): the returned embedding is F(x) = mean over the 9 one-pixel shifts of a learned MLP f, used both as the clean JEPA target (SIGReg applied to F) and at encode time. A single masked shifted context f(view) must predict F(x), so the predictor learns to map a corrupted, misaligned glimpse onto the shift-orbit embedding; the probe then sees exactly invariant, lower-variance features.
# TAGS: architecture, target-encoder, views, objective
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

def all_shifts(x):
    # x: (B,64) -> (B,9,64): every shift by up to 1 pixel (index 4 = no shift)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)

def shift(x, gen):
    B = x.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    return all_shifts(x)[torch.arange(B), s]

def apply_keep(img, keep):
    # img (B,64), keep (B,16) over 2x2 patches -> view (B,128) = [masked pixels, mask]
    B = img.shape[0]
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def random_keep(B, gen, lo, hi):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    return (rank >= k).float()

def make_view(x, gen, lo=3, hi=9):
    return apply_keep(shift(x, gen), random_keep(x.shape[0], gen, lo, hi))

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

def orbit_embed(enc, x):
    # Reynolds operator: average f over the 9-element shift orbit of the clean image
    B = x.shape[0]
    S = all_shifts(x).reshape(B * 9, 64)
    return enc(clean_view(S)).view(B, 9, EMB_DIM).mean(1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return orbit_embed(enc, torch.from_numpy(Xnp.astype(np.float32))).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time(); T = time_budget_s * 0.75
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; B = 192
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        x = Xt[torch.randint(0, N, (B,), generator=gen)]
        zt = orbit_embed(enc, x)                          # invariant clean target (gradient flows, as in baseline)
        za = enc(make_view(x, gen)); zb = enc(make_view(x, gen))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
