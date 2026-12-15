# IDEA: Cross-image JEPA with reliable pairing: each masked view predicts the EMA teacher's clean embedding of its own image AND of one of its 5 shift-tolerant nearest neighbours in raw PIXEL space over the whole unlabeled set (precomputed once, ~97% same digit). Round-1 neighbour targets mined in-batch from the still-forming latent were noisy; full-set pixel kNN gives class-level positives from step 0, tightening classes beyond what augmentation can.
# TAGS: data-use, objective, target-encoder, views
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
    # (B,64) -> (B,9,64): every shift by up to 1 pixel
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)

def shift(x, gen):
    B = x.shape[0]
    idx = torch.randint(0, 9, (B,), generator=gen)
    return all_shifts(x)[torch.arange(B), idx]

def patch_keep(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(x, keep):
    m = up(keep)
    return torch.cat([x * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=2e-3):
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def ema(tea, enc, m):
    with torch.no_grad():
        for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def pixel_neighbours(Xt, k=5):
    # Shift-tolerant nearest neighbours in raw pixel space over the unlabeled set (used only to pick
    # which image a view is paired with, never as the embedding).
    N = Xt.shape[0]
    S = all_shifts(Xt)                                   # (N,9,64)
    d = torch.full((N, N), float("inf"))
    for s in range(9):
        d = torch.minimum(d, torch.cdist(Xt, S[:, s]))
    d.fill_diagonal_(float("inf"))
    return d.topk(k, largest=False).indices             # (N,k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(X)
    with torch.no_grad(): NB = pixel_neighbours(Xt, k=5)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    lam = 0.05; B = 256; T = time_budget_s * 0.8
    ones = torch.ones(B, 16)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        ii = torch.randint(0, len(Xt), (B,), generator=gen)
        jj = NB[ii, torch.randint(0, NB.shape[1], (B,), generator=gen)]
        b, bn = Xt[ii], Xt[jj]
        with torch.no_grad():
            tgt = tea(view(b, ones)); tgt_n = tea(view(bn, ones))
        zc = enc(view(b, ones))
        w = 0.6 * min(1.0, frac / 0.15)                          # ramp neighbour target in
        loss_pred = 0; reg = sigreg(zc)
        for _ in range(2):
            nd = torch.randint(4, 11, (B,), generator=gen)
            za = enc(view(shift(b, gen), patch_keep(B, nd, gen)))
            pa = pred(za)
            loss_pred = loss_pred + (F.mse_loss(pa, tgt) + w * F.mse_loss(pa, tgt_n)) / (2 * (1 + w))
            reg = reg + sigreg(za)
        loss = (1 - lam) * loss_pred + lam * reg / 3
        opt.zero_grad(); loss.backward(); opt.step()
        ema(tea, enc, 0.99 + 0.009 * min(frac, 1.0))
    return make_encode(enc)
