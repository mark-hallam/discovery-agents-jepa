# IDEA: Replace the learned MLP predictor by a closed-form ridge-regression predictor re-solved on every batch and differentiated through (system identification / meta-learning's R2D2 trick). The loss becomes "how LINEARLY predictable is one view's latent from the other's", so the encoder is pushed to make structure linear, matching the linear probe, and no predictor lags the encoder.
# TAGS: predictor, objective, optimisation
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

_ROW = torch.arange(8).view(1, 8, 1)
_COL = torch.arange(8).view(1, 1, 8)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B, 1, 1), generator=gen); dx = torch.randint(0, 3, (B, 1, 1), generator=gen)
    idx = (_ROW + dy) * 10 + (_COL + dx)
    return img.reshape(B, 100).gather(1, idx.reshape(B, 64))

def patch_mask(B, n_drop, gen):
    # (B,64) 0/1 pixel mask dropping n_drop (int or (B,1) tensor) of 16 2x2 patches, plus (B,16) patch mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    pix = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return pix, keep

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def ridge_predict(zs, zt, zq, ridge):
    # fit W,b on (zs -> zt) [support half], apply to zq [query half]; all differentiable
    mu_s, mu_t = zs.mean(0, keepdim=True), zt.mean(0, keepdim=True)
    A = zs - mu_s
    G = A.T @ A + ridge * A.shape[0] * torch.eye(A.shape[1])
    W = torch.linalg.solve(G, A.T @ (zt - mu_t))
    return (zq - mu_s) @ W + mu_t

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 384; h = B // 2; T = time_budget_s * 0.85

    def view(x):
        m, _ = patch_mask(x.shape[0], 4, gen)
        return torch.cat([shift(x, gen) * m, m], 1)

    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        za, zb = enc(view(b)), enc(view(b))
        # cross-fitted: predictor solved on one half of the batch, scored on the other half (no in-sample cheating)
        loss_pred = 0.0
        for s, q in ((slice(0, h), slice(h, B)), (slice(h, B), slice(0, h))):
            loss_pred = loss_pred + F.mse_loss(ridge_predict(za[s], zb[s], za[q], 0.1), zb[q]) \
                                  + F.mse_loss(ridge_predict(zb[s], za[s], zb[q], 0.1), za[q])
        loss = (1 - lam) * 0.5 * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
