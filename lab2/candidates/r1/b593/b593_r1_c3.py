# IDEA: Questions the assumption that one-pixel shifts are the right nuisance: views are random smooth affine warps (rotation, scale, shear, sub-pixel translation; image-registration tooling) so prediction must be invariant to handwriting-style variation, and the masked warped context predicts the EMA embedding of a differently-warped UNMASKED view. encode() averages the embedding over a few small warps (test-time orbit averaging).
# TAGS: views, masking, target-encoder
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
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
    d = torch.randint(0, 3, (B, 2), generator=gen)
    out = torch.empty(B, 1, 8, 8)
    for dy in range(3):
        for dx in range(3):
            m = (d[:, 0] == dy) & (d[:, 1] == dx)
            if m.any(): out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def drop_mask(B, gen, n_drop=4):
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen):
    return pack(shift(x, gen), drop_mask(x.shape[0], gen))

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def ema_update(tgt, src, m):
    with torch.no_grad():
        for pt, ps in zip(tgt.parameters(), src.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def warp(x, gen, strength=1.0):
    B = x.shape[0]
    r = lambda: torch.rand(B, generator=gen) * 2 - 1
    ang = r() * 0.26 * strength; sc = 1 + r() * 0.15 * strength; sh = r() * 0.2 * strength
    asp = 1 + r() * 0.1 * strength
    c, s = torch.cos(ang), torch.sin(ang)
    th = torch.zeros(B, 2, 3)
    th[:, 0, 0] = c / (sc * asp); th[:, 0, 1] = (-s + sh) / sc
    th[:, 1, 0] = s / sc;         th[:, 1, 1] = c * asp / sc
    th[:, :, 2] = (torch.rand(B, 2, generator=gen) * 2 - 1) * 0.25 * strength   # up to 1 px
    grid = F.affine_grid(th, (B, 1, 8, 8), align_corners=False)
    return F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    T = time_budget_s * 0.78; ones = torch.ones(256, 1, 8, 8)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        va = pack(warp(b, gen), drop_mask(256, gen)); vb = pack(warp(b, gen), drop_mask(256, gen))
        za, zb = enc(va), enc(vb)
        with torch.no_grad():
            ta = tgt(pack(warp(b, gen, 0.5), ones)); tb = tgt(pack(warp(b, gen, 0.5), ones))
        loss_pred = F.mse_loss(pred(za), tb) + F.mse_loss(pred(zb), ta)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        ema_update(tgt, enc, 0.99)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            g = torch.Generator().manual_seed(1234)
            z = enc(clean(x)) * 2
            for _ in range(6):
                z = z + enc(clean(warp(x, g, 0.4).reshape(-1, 64)))
            return (z / 8).numpy()
    return encode
