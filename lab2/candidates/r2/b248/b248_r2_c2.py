# IDEA: Assumption dropped: "the encoder must be a deep MLP and linear maps are the enemy". PCA wins because a linear map cannot memorise instance noise. Here the learned encoder is a gradient-trained LINEAR path plus a zero-initialised, strongly weight-decayed, low-LR nonlinear residual, trained by latent prediction of the clean latent from masked/shifted contexts, so nonlinearity is only spent where prediction really needs it.
# TAGS: architecture, optimisation, views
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = F.unfold(img, 8)                                  # (B, 64, 9)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), :, idx]                     # (B, 64)

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with exactly n_drop zeros per row (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop).float()

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    # cosine decay driven by elapsed fraction of the time budget
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr * g.get('lr_mult', 1.0)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)                         # learned linear path (trained by SGD, not fitted in closed form)
        self.res = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
        nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)
    def forward(self, v): return self.lin(v) + self.res(v)

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW([
        {'params': list(enc.lin.parameters()) + list(pred.parameters()), 'weight_decay': 1e-4, 'lr_mult': 2.0},
        {'params': enc.res.parameters(), 'weight_decay': 0.1, 'lr_mult': 0.3},
    ], lr=1e-3)
    Xt = torch.from_numpy(X); lam = 0.05; budget = time_budget_s * 0.85
    B = 256; ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(pack(b, ones))
        za = enc(pack(shift(b, gen), up(rand_keep(B, 6, gen))))
        zb = enc(pack(shift(b, gen), up(rand_keep(B, 6, gen))))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
