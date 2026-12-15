# IDEA: Borrow the Reynolds operator from invariant theory: the prediction target is the group-averaged embedding of the CLEAN image over all 9 one-pixel shifts (an exactly shift-invariant target, not a noisy single shifted view), masked+shifted contexts predict it, and encode() applies the same group average at test time so the probe reads exactly the trained, invariant quantity.
# TAGS: target-encoder, views, objective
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
    # (9, B, 64): every shift by up to 1 pixel (zero padded); index 4 is the identity
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def shift(x, gen):
    B = x.shape[0]
    return all_shifts(x)[torch.randint(0, 9, (B,), generator=gen), torch.arange(B)]

def masked_view(x, gen, lo=3, hi=7):
    # random shift, then drop between lo and hi of 16 2x2 patches per sample; returns (B,128) = [masked image, mask]
    B = x.shape[0]
    n_drop = torch.randint(lo, hi + 1, (B,), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop[:, None]).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([shift(x, gen) * mask, mask], 1)

def full(x): return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def reynolds(enc, x):
    # average of the clean embedding over the 9-element shift "group" (Reynolds operator)
    S = all_shifts(x)                                   # (9,B,64)
    z = enc(full(S.reshape(-1, 64))).view(9, x.shape[0], EMB_DIM)
    return z.mean(0)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1.5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; K = 2; B = 192
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 1.5e-3, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = reynolds(enc, b)                                     # invariant target (gradient flows; SIGReg prevents collapse)
        zc = enc(torch.cat([masked_view(b, gen) for _ in range(K)], 0))
        loss_pred = F.mse_loss(pred(zc), zt.repeat(K, 1))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(zc))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return reynolds(enc, torch.from_numpy(Xnp.astype(np.float32))).numpy()
    return encode
