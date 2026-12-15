# IDEA: Neighbour-prediction JEPA (label propagation borrowed from graph semi-supervised learning). Drop the assumption that the target must be a view of the same image: after a warm-up, a view of image i also predicts the embedding of a view of one of i's 3 nearest latent neighbours (bank refreshed every 50 steps). This pulls same-class images together, which is what a 10-label-per-class probe needs.
# TAGS: data-use, objective, views, optimisation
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

def make_view(x, gen, n_drop=4, min_drop=None):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches
    # (vectorised; if min_drop is given the number dropped is uniform in [min_drop, n_drop]).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
    img = img[torch.arange(B)[:, None, None], 0, rows, cols].unsqueeze(1)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if min_drop is None:
        nd = torch.full((B, 1), n_drop)
    else:
        nd = torch.randint(min_drop, n_drop + 1, (B, 1), generator=gen)
    keep = (rank >= nd).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # time-based cosine decay so the schedule adapts to whatever budget is given
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8
    K = 3; nbr = None; steps = 0; Xc = clean_view(Xt)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        # neighbour weight: 0 during warm-up (first 20%), ramps to 0.5 by 50% of the budget
        w_n = 0.5 * min(max((frac - 0.2) / 0.3, 0.0), 1.0)
        if w_n > 0 and (nbr is None or steps % 50 == 0):
            with torch.no_grad():
                Z = enc(Xc); Z = Z - Z.mean(0); Z = F.normalize(Z, dim=1)
                S = Z @ Z.T; S.fill_diagonal_(-2.0)
                nbr = S.topk(K, dim=1).indices            # (N, K)
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen, 4, 0)), enc(make_view(b, gen, 4, 0))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        if w_n > 0:
            j = nbr[idx, torch.randint(0, K, (256,), generator=gen)]
            zn = enc(make_view(Xt[j], gen, 4, 0))
            loss_nb = F.mse_loss(pa, zn) + F.mse_loss(pb, zn)
            loss_pred = (1 - w_n) * loss_pred + w_n * loss_nb
            reg = (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        else:
            reg = (sigreg(za) + sigreg(zb)) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
