# IDEA: Drop the assumption that the target must be another corrupted view: two masked+shifted context views each predict the embedding of the CLEAN, unshifted image (which is what encode() sees at test time), and SIGReg is applied to the clean embeddings. Removes the train/test input mismatch and makes the embedding a denoised latent.
# TAGS: views, objective, masking, optimisation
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

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
    img = img[torch.arange(B)[:, None, None], 0, rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # time-based warmup + cosine decay, so the schedule fits whatever the budget allows
    lr = base * min(1.0, frac / 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; steps = 0
    limit = time_budget_s * 0.85
    while steps < 20000:
        el = time.time() - t0
        if el >= limit: break
        set_lr(opt, el / limit)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        # context views get heavier, varying masking; the target is the untouched image
        na = int(torch.randint(4, 9, (1,), generator=gen)); nb = int(torch.randint(4, 9, (1,), generator=gen))
        za, zb = enc(make_view(b, gen, na)), enc(make_view(b, gen, nb))
        zc = enc(clean_view(b))
        loss_pred = F.mse_loss(pred(za), zc) + F.mse_loss(pred(zb), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
