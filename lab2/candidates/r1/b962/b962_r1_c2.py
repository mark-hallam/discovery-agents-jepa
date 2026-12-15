# IDEA: Neighbour-target JEPA. The untested assumption is that the prediction target must be the same image; with 1,300 images the encoder can then win by instance hashing. After a warm-up, half the targets are the embedding of a view of one of the image's 3 nearest latent neighbours, so only features shared across a neighbourhood (class-like) stay predictable.
# TAGS: objective, data-use, views, optimisation
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift_img(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). x: (B,64) -> (B,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 8, 8)   # all 9 shifts
    k = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), k]

def patch_mask(B, n_drop, gen):
    # drop n_drop[b] of 16 2x2 patches per sample (vectorised). n_drop: int or (B,) tensor
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)          # random ranks 0..15
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (r >= nd.unsqueeze(1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift_img(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: 5% linear warm-up then cosine to 5% of base
    lr = base * frac / 0.05 if frac < 0.05 else base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - 0.05) / 0.95))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode

def neighbours(enc, Xt, k=3):
    with torch.no_grad():
        z = enc(full_view(Xt)); z = z - z.mean(0); z = F.normalize(z, dim=1)
        s = z @ z.t(); s.fill_diagonal_(-2.0)
        return s.topk(k, dim=1).indices                               # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    nn_idx = None; last_refresh = -1.0; K = 3
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        idx = torch.randint(0, N, (B,), generator=gen)
        tgt = idx
        if frac > 0.2:                                                # warm-up on own-image targets first
            if nn_idx is None or frac - last_refresh > 0.04:
                nn_idx = neighbours(enc, Xt, K); last_refresh = frac
            pick = nn_idx[idx, torch.randint(0, K, (B,), generator=gen)]
            use = torch.rand(B, generator=gen) < 0.5
            tgt = torch.where(use, pick, idx)
        za, zb = enc(make_view(Xt[idx], gen)), enc(make_view(Xt[tgt], gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
