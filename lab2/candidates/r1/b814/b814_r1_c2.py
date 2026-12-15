# IDEA: Replace the MLP with a small convolutional encoder (image+mask as 2 channels) and train LeJEPA multi-view style: 2 lightly masked "global" views and 2 heavily masked "local" views per image, every view predicts the mean embedding of the global views. Conv weight sharing suits 1,300 images and shifts; centre prediction gives a lower-variance target.
# TAGS: architecture, objective, views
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
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allsh = F.unfold(img, 8)                               # (B, 64, 9): the 9 possible shifts
    k = torch.randint(0, 9, (B,), generator=gen)
    img = allsh[torch.arange(B), :, k]                     # (B, 64)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac, warm=0.03):
    # linear warmup then cosine decay, driven by the fraction of the time budget used
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 24, 3, padding=1)
        self.c2 = nn.Conv2d(24, 48, 3, padding=1, stride=2)     # -> 4x4
        self.c3 = nn.Conv2d(48, 64, 3, padding=1, stride=2)     # -> 2x2
        self.head = nn.Sequential(nn.Linear(256, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        h = v.view(B, 2, 8, 8)
        h = F.gelu(self.c1(h)); h = F.gelu(self.c2(h)); h = F.gelu(self.c3(h))
        return self.head(h.reshape(B, -1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0; T = time_budget_s * 0.82; B = 128
    drops = [2, 2, 7, 7]                                           # 2 global, 2 local views
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        views = torch.cat([make_view(b, gen, d) for d in drops], 0)
        z = enc(views).view(len(drops), B, EMB_DIM)
        centre = z[:2].mean(0)                                     # mean of global-view embeddings
        loss_pred = ((pred(z.view(-1, EMB_DIM)).view_as(z) - centre.unsqueeze(0)) ** 2).mean()
        loss_reg = sum(sigreg(z[i]) for i in range(len(drops))) / len(drops)
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
