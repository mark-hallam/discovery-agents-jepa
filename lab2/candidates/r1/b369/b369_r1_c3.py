# IDEA: Convolutional encoder with a multi-view centroid target: a small CNN (weight sharing suits 8x8 images and 1,300 samples better than a 128->256 MLP) encodes 4 views per image, and the predictor maps every view to the mean embedding of the image's views (LeJEPA-style), a lower-variance target than a single noisy view.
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

def shift(x, gen, max_s=1):
    # per-sample random shift by up to max_s pixels (vectorised)
    B = x.shape[0]; P = max_s
    img = F.pad(x.view(B, 8, 8), (P, P, P, P))
    dy = torch.randint(0, 2 * P + 1, (B,), generator=gen); dx = torch.randint(0, 2 * P + 1, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols]          # (B, 8, 8)

def patch_mask(B, n_drop, gen):
    # drop n_drop (int or (B,) tensor) of 16 2x2 patches per sample; returns (B, 64) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (rank >= nd[:, None]).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def make_view(x, gen, n_drop=4, max_s=1):
    B = x.shape[0]
    img = shift(x, gen, max_s).reshape(B, 64)
    mask = patch_mask(B, n_drop, gen) if (torch.is_tensor(n_drop) or n_drop > 0) else torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class ConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 24, 3, padding=1); self.c2 = nn.Conv2d(24, 48, 3, padding=1)
        self.fc1 = nn.Linear(48 * 4 * 4, 192); self.fc2 = nn.Linear(192, EMB_DIM)
    def forward(self, v):
        x = v.view(-1, 2, 8, 8)                       # channels: masked image, mask
        x = F.gelu(self.c1(x))
        x = F.avg_pool2d(F.gelu(self.c2(x)), 2)       # (B, 48, 4, 4)
        return self.fc2(F.gelu(self.fc1(x.flatten(1))))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = ConvEncoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 128; V = 4; lim = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= lim: break
        set_lr(opt, 2e-3, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        v = make_view(b.repeat(V, 1), gen, n_drop=5)
        z = enc(v)                                    # (V*B, D)
        zv = z.view(V, B, EMB_DIM)
        centre = zv.mean(0, keepdim=True)             # centroid of the image's views (gradient flows)
        loss_pred = F.mse_loss(pred(z).view(V, B, EMB_DIM), centre.expand(V, B, EMB_DIM))
        loss = (1 - lam) * loss_pred + lam * sigreg(z)
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
