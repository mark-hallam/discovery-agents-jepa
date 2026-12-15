# IDEA: Drop the assumption that the latent target must be the same 16-d embedding. The 16-d embedding of a masked view must also predict a 256-d hidden-layer latent of an EMA target encoder on the clean image, so the bottleneck is pushed to keep as much predictable information as possible (PCA-like coverage) instead of only augmentation-invariant bits.
# TAGS: objective, target-encoder, predictor
import copy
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
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    img = img[:, :, dy:dy + 8, dx:dx + 8]
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.head = nn.Linear(256, EMB_DIM)
    def forward(self, v): return self.head(self.body(v))

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    pred_h = nn.Sequential(nn.Linear(EMB_DIM, 256), nn.GELU(), nn.Linear(256, 256))
    params = list(enc.parameters()) + list(pred.parameters()) + list(pred_h.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        with torch.no_grad():
            h = tgt.body(clean_view(b))
            h = (h - h.mean(0)) / (h.std(0) + 1e-4)       # per-feature standardised hidden latent target
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_z = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss_h = F.mse_loss(pred_h(za), h) + F.mse_loss(pred_h(zb), h)
        loss = (1 - lam) * (0.5 * loss_z + loss_h) + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pt, pe in zip(tgt.parameters(), enc.parameters()): pt.mul_(0.99).add_(pe, alpha=0.01)
    return make_encode(enc)
