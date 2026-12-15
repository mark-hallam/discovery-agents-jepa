# IDEA: Drop the assumption that both views come from the same image: after a warm-up, the prediction target is the latent of a masked view of a *different* image, a nearest neighbour in the current embedding space, so the invariance learned is to writer-to-writer variation (what a 10-shot probe needs), not only to shift/mask.
# TAGS: data-use, views, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def shift_imgs(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    win = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).unfold(2, 8, 1).unfold(3, 8, 1)  # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx]        # (B,8,8)

def mask_imgs(img, gen, n_drop=4):
    # img: (B,8,8). Drop n_drop (int or per-sample tensor) of 16 2x2 patches (vectorised).
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if isinstance(n_drop, int) else n_drop.view(B, 1)
    keep = (rank >= nd).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen):
    return mask_imgs(shift_imgs(x, gen), gen, 4)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def _setup(seed):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    return gen, enc, pred, opt

def _set_lr(opt, frac):
    # cosine decay over elapsed-time fraction, so any step count fits the budget
    lr = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    gen, enc, pred, opt = _setup(seed)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    T = time_budget_s * 0.8; K = 4; nn_idx = None; last_refresh = -10**9
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        _set_lr(opt, frac)
        if frac > 0.2 and steps - last_refresh >= 60:
            # refresh neighbour graph from clean embeddings (no gradient); mutual-kNN filtered
            with torch.no_grad():
                z = enc(clean_view(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
                z = F.normalize(z, dim=1); S = z @ z.T; S.fill_diagonal_(-2.0)
                cand = S.topk(K, dim=1).indices                       # (N,K)
                mutual = (cand[cand] == torch.arange(N).view(N, 1, 1)).any(2)  # j has i among its kNN
                self_idx = torch.arange(N).view(N, 1).expand(N, K)
                nn_idx = torch.where(mutual, cand, self_idx)         # non-mutual -> fall back to self
            last_refresh = steps
        idx = torch.randint(0, N, (256,), generator=gen)
        tgt = idx
        if nn_idx is not None:
            pick = nn_idx[idx, torch.randint(0, K, (256,), generator=gen)]
            use = torch.rand(256, generator=gen) < 0.7
            tgt = torch.where(use, pick, idx)
        za, zb = enc(make_view(Xt[idx], gen)), enc(make_view(Xt[tgt], gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return _finish(enc)
