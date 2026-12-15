# IDEA: Combine the two strongest round-1 stepping stones: masked/shifted contexts predict the latent of the CLEAN image (0.843) with a small conv encoder over (image, mask) channels and an EMA-averaged encoder for inference (0.821). encode() also averages the EMA embedding over the 9 one-pixel shifts of the clean image (centre-weighted), so test embeddings are smoothed over the same shift group the predictor learned to ignore.
# TAGS: architecture, target-encoder, optimisation, views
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

def shift_all(img):
    # img (B,1,8,8) -> (9,B,1,8,8): every shift by up to 1 pixel (zero padded)
    p = F.pad(img, (1, 1, 1, 1))
    return torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)

def patch_mask(B, gen, n_drop):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop.view(B, 1) if isinstance(n_drop, torch.Tensor) else n_drop
    keep = (rank >= nd).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def make_view(x, gen, n_drop=4):
    # per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample
    B = x.shape[0]
    allv = shift_all(x.view(B, 1, 8, 8))
    img = allv[torch.randint(0, 9, (B,), generator=gen), torch.arange(B)]
    mask = patch_mask(B, gen, n_drop)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g["lr"] = lr

class ConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1, stride=2)
        self.head = nn.Sequential(nn.Linear(32 * 16, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v):
        x = v.view(-1, 2, 8, 8)
        x = F.gelu(self.c2(F.gelu(self.c1(x))))
        return self.head(x.flatten(1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = ConvEncoder(); ema = ConvEncoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    budget = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        zc = enc(clean_view(b))
        za, zb = enc(make_view(b, gen, 6)), enc(make_view(b, gen, 6))
        loss_pred = F.mse_loss(pred(za), zc) + F.mse_loss(pred(zb), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        with torch.no_grad():
            d = min(0.995, (1 + steps) / (10 + steps))
            for pe, p in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(p, alpha=1 - d)
    ema.eval()
    wts = torch.full((9,), 0.5 / 8); wts[4] = 0.5   # index 4 = no shift
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            allv = shift_all(x.view(M, 1, 8, 8)).reshape(9 * M, 64)
            z = ema(clean_view(allv)).view(9, M, EMB_DIM)
            return (z * wts.view(9, 1, 1)).sum(0).numpy()
    return encode
