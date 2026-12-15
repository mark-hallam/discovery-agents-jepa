# IDEA: Put the Reynolds operator (group averaging from invariant theory) inside the encoder: the embedding is the mean of a shared MLP over all 9 one-pixel shifts of the input, so it is exactly shift-invariant at train AND probe time; masked contexts predict the clean latent of either the same image or a shift-tolerant nearest neighbour (cross-image JEPA, our best round-1 stepping stone), so capacity goes to shape, not position.
# TAGS: architecture, views, data-use, objective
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

def patch_mask(B, gen, lo, hi):
    # per-sample: drop between lo and hi (inclusive) of the 16 2x2 patches; returns (B,1,8,8) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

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

def all_shifts(img):
    # img: (B,C,8,8) -> (B,9,C,8,8), the 9 one-pixel shifts with zero fill
    p = F.pad(img, (1, 1, 1, 1))
    return torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)

class InvEncoder(nn.Module):
    # E(v) = (1/9) sum_s f(shift_s v): exact invariance to the 9-element shift set (Reynolds average)
    def __init__(self):
        super().__init__(); self.f = Encoder()
    def forward(self, img, mask):
        B = img.shape[0]
        v = all_shifts(torch.cat([img.view(B, 1, 8, 8), mask.view(B, 1, 8, 8)], 1))   # (B,9,2,8,8)
        v = torch.cat([v[:, :, 0].reshape(B, 9, 64), v[:, :, 1].reshape(B, 9, 64)], 2)  # (B,9,128)
        return self.f(v).mean(1)

def masked(x, gen, lo, hi):
    B = x.shape[0]
    m = patch_mask(B, gen, lo, hi).view(B, 64)
    return x * m, m

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(x, torch.ones_like(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time(); T = time_budget_s * 0.8
    enc = InvEncoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; K = 3; p_nbr = 0.4
    with torch.no_grad():
        # shift-tolerant (tangent-distance-like) neighbour graph in pixel space; only chooses target images
        S = all_shifts(Xt.view(N, 1, 8, 8)).reshape(N, 9, 64)
        d = torch.stack([torch.cdist(S[:, s], Xt) for s in range(9)], 0).min(0).values
        d.fill_diagonal_(float('inf'))
        nbr = d.topk(K, largest=False).indices
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        idx = torch.randint(0, N, (192,), generator=gen)
        pick = nbr[idx, torch.randint(0, K, (192,), generator=gen)]
        idx_t = torch.where(torch.rand(192, generator=gen) < p_nbr, pick, idx)
        b, bt = Xt[idx], Xt[idx_t]
        zt = enc(bt, torch.ones_like(bt))                        # clean target latent (self or neighbour)
        za = enc(*masked(b, gen, 3, 9)); zb = enc(*masked(b, gen, 3, 9))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
