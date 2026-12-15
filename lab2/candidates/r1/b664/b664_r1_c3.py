# IDEA: Drop the assumption that the prediction target lives in the same 16-d space as the output. The 16-d embedding of a masked view must predict the standardised 256-d hidden latent of an EMA target encoder on the clean image (a rate-distortion bottleneck from information theory): the code must keep whatever best explains a rich latent, not just what is easy to make invariant.
# TAGS: objective, target-encoder, predictor, architecture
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
    # x: (B, 64). Per-image random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        img = F.pad(img, (1, 1, 1, 1))
        dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
        rows = (dy[:, None] + _AR[None, :])[:, :, None].expand(B, 8, 8)
        cols = (dx[:, None] + _AR[None, :])[:, None, :].expand(B, 8, 8)
        img = img[torch.arange(B)[:, None, None], rows, cols]
    if n_drop > 0:
        order = torch.rand(B, 16, generator=gen).argsort(1)
        keep = (order >= n_drop).float()
        mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    else:
        mask = torch.ones(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.head = nn.Linear(256, EMB_DIM)
    def forward(self, v): return self.head(self.trunk(v))

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
import copy

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 256), nn.GELU(), nn.Linear(256, 256 + EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za = enc(make_view(b, gen, n_drop=4)); zb = enc(make_view(b, gen, n_drop=6))
        with torch.no_grad():
            vt = make_view(b, gen, n_drop=0)
            h = tgt.trunk(vt); z = tgt.head(h)
            y = torch.cat([h, z], 1)
            y = (y - y.mean(0)) / (y.std(0) + 1e-4)   # per-dim standardised latent target: scale cannot be gamed
        loss_pred = (F.mse_loss(pred(za), y) + F.mse_loss(pred(zb), y)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.99 + 0.009 * frac
        with torch.no_grad():
            for pt, pe in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(pe, alpha=1 - m)
    return make_encode(enc)
